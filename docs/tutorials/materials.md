# Materials

GraxPy accepts material inputs anywhere a grating or multilayer asks for a material. The resolver supports four
patterns, in this order:

- A string elemental material name such as `"Si"`, `"Pt"`, or `"Au"` when a packaged Henke table exists for that
  symbol.
- A `grax.MaterialSpec` with `name` and optional `density_g_cm3` when you want to override the default density.
- A pandas DataFrame-like object with columns `Energy(eV)`, `Delta`, and `Beta`.
- An xrt-compatible object with `get_refractive_index()`.

String material names are the recommended default for elemental Henke lookups. DataFrame-like optical-constants tables
remain supported for custom workflows, and xrt material objects still work for backward compatibility during the
transition. When xrt objects are used, GraxPy emits a `FutureWarning` so the deprecation is visible at runtime.

## String material names

For common elemental materials, you can pass the material symbol directly:

```python
import grax

grating = grax.LaminarGrating(
    substrate_material="Si",
    layer_material="Pt",
    top_cap_material="C",
)
```

At solve time, GraxPy loads the packaged Henke table for the symbol, converts it to `Delta` and `Beta` using the
built-in density metadata for that element, and interpolates `n = 1 - delta + i beta` at the requested photon energy.

If a material name is not available, the error includes the full supported-material list.

## Density overrides

When you know the actual sample density, use `grax.MaterialSpec` so the override travels with the material input:

```python
import grax

gold_film = grax.MaterialSpec("Au", density_g_cm3=19.0)

grating = grax.BlazedGrating(
    substrate_material="Si",
    layer_material=gold_film,
)
```

This is useful for thin films, porous coatings, and other samples that do not behave like bulk material. The Web UI now
prefills the density fields with the built-in default values; edit them only when your sample density differs from the
tabulated bulk value.

## Compound formulas

For compounds without bundled Henke tables, use `grax.MaterialSpec` with a flat chemical formula and an explicit
density:

```python
import grax

silica = grax.MaterialSpec("SiO2", density_g_cm3=2.53)
boron_carbide = grax.MaterialSpec("B4C", density_g_cm3=2.52)

grating = grax.LaminarGrating(
    substrate_material=grax.MaterialSpec("Si", density_g_cm3=2.3296),
    layer_material=silica,
    top_cap_material=boron_carbide,
)
```

GraxPy supports flat stoichiometric formulas such as `SiO2`, `Al2O3`, `B4C`, and `Cr2O3`. It combines the elemental
Henke scattering factors using the formula stoichiometry and the provided mass density. In v1, grouped formulas such
as `Ca(OH)2`, hydrate or dot notation, charges, and fractional stoichiometry are rejected with a validation error.

## Built-in Henke density table

The following table is generated from the same runtime density registry that the string-material resolver and the Web
UI use.

```{include} generated/material_density_table.md
```

## Energy ranges and optical tables

The Henke tables give both scattering factors only from about 29 eV for most elements (lower for a few, such as Pt,
Cr and Mg). grax never extends a table beyond its range: an energy that no data covers raises
`grax.OpticalRangeError`.

Below the Henke range grax uses measured tables. It ships these, all from the
[refractiveindex.info database](https://refractiveindex.info) (CC0):

| Table id | Material | Energy range | Source |
| --- | --- | --- | --- |
| `al-rakic-1995` | Al, evaporated films | 0.006 eV to 10 keV | Rakic 1995 |
| `mgf2-rodriguez-de-marcos-2017` | MgF2 film | 0.62 to 41 eV | Rodriguez-de Marcos et al. 2017 |
| `sio2-rodriguez-de-marcos-2016` | SiO2 film | 0.82 to 41 eV | Rodriguez-de Marcos et al. 2016 |
| `si-franta-2017` | crystalline Si | 0.004 to 40 eV | Franta et al. 2017 |

Films measured under other conditions can differ from yours.

By default each run takes, per material, Henke if it covers all energies of the run, and otherwise one table that does
(shipped, then Palik, then your own).

If no single table covers the run, the tables are combined: each energy takes the first of Henke, shipped, Palik and
your own tables that has data there. grax warns, and the report and saved results name the table serving each range.
Expect a possible step where the tables change. The material density applies to the Henke part only, so it cannot be
varied in such a run. You can also request a combination, for example `table="henke+si-franta-2017"`. A single table
that you choose is never extended: if it does not cover the run, that is an error.

```python
import grax

aluminium = grax.MaterialSpec("Al", table="al-rakic-1995")  # or table="henke"

report = grax.check_optical_tables(grating, [3.7, 40.0])
for check in report.checks:
    print(check.material, check.table_id, check.energy_range_ev, check.ok, check.message)
```

Measured tables do not depend on density.

### Your own optical constants

A text file needs a header naming its columns: `energy_eV`, `wavelength_nm` or `wavelength_um`, followed by `n` and `k`
or `delta` and `beta`.

```text
wavelength_nm,n,k
100,1.62,0.02
200,1.43,0.00
```

```python
table = grax.add_optical_table("my_mgf2.csv", "MgF2", "my_tables", source="measured 2026")
film = grax.MaterialSpec("MgF2", table=table)
```

In a new session, register the folder with `grax.add_optical_table_directory("my_tables")`.

### Palik data

grax does not distribute the Palik tables, which are under copyright. You can download them for your own use from
[a public collection](https://github.com/ulfgri/nk):

```bash
grax-fetch-palik Al MgF2 --data-dir .grax-web
```

`grax.palik.PALIK_FILES` lists the file names grax can read. Misprinted values in a file are left out, not guessed. If
you publish results obtained with these data, cite E. D. Palik (ed.), *Handbook of Optical Constants of Solids*,
Academic Press (1985), [doi:10.1016/C2009-0-20920-2](https://doi.org/10.1016/C2009-0-20920-2) (volume I).

`grax.remove_optical_table(table_id, folder)` deletes a table from a folder; for an included table it only hides it
there, and `grax.restore_optical_table` brings it back.

In the Web UI, tick materials under **Palik tables** on the Optical data page instead. The tables are stored in
`.grax-web/materials`, where the Web UI finds them. Data sets within a file stay separate and
gaps are not bridged.

## Optical constants from files

Most examples load CXRO-style optical constants into pandas DataFrames:

```python
import pandas as pd

platinum = pd.read_csv(
    optical_constants_dir / "Pt_cxro.txt",
    skiprows=1,
    sep=r"\s*,\s*|\s+",
    engine="python",
)
platinum.attrs["name"] = "Pt-cxro"
```

The name stored in `attrs["name"]` is used for plot labels and debug output.

## xrt compatibility

```python
from xrt.backends.raycing import materials as xrt_materials

platinum = xrt_materials.Material(
    "Pt",
    rho=21.45,
    table="Henke",
    name="Pt-xrt",
)
```

This path still works for compatibility, but GraxPy warns that xrt material support is deprecated and will be removed
in a future version. For new code, prefer string material names or `grax.MaterialSpec`.

## Shared material list

The Web UI and the Python API use the same packaged Henke material list and density registry. If you need the
available elemental symbols programmatically, use `grax.available_material_symbols()`. If you need the built-in
density table, use `grax.material_density_catalog()`.
