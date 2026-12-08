"""Convert tabulated n,k files of the refractiveindex.info database into grax tables.

The database is released under CC0 1.0
(https://github.com/polyanskiy/refractiveindex.info-database). Download the
YAML files named in ``DATASETS`` into one folder, then run::

    python tools/convert_refractiveindex_yaml.py FOLDER
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from grax.optical_tables import HC_EV_NM, SHIPPED_DIRECTORY, save_optical_table

DATABASE = "refractiveindex.info database (CC0)"
DATASETS = (
    (
        "al.yml",
        "al-rakic-1995",
        "Al",
        "Al, Rakic 1995 (evaporated films)",
        "A. D. Rakic, Appl. Opt. 34, 4755 (1995), doi:10.1364/AO.34.004755",
    ),
    (
        "mgf2.yml",
        "mgf2-rodriguez-de-marcos-2017",
        "MgF2",
        "MgF2, Rodriguez-de Marcos 2017 (film, 250 C)",
        "L. V. Rodriguez-de Marcos et al., Opt. Mater. Express 7, 989 (2017), doi:10.1364/OME.7.000989",
    ),
    (
        "sio2.yml",
        "sio2-rodriguez-de-marcos-2016",
        "SiO2",
        "SiO2, Rodriguez-de Marcos 2016 (film, 300 C)",
        "L. V. Rodriguez-de Marcos et al., Opt. Mater. Express 6, 3622 (2016), doi:10.1364/OME.6.003622",
    ),
    (
        "si.yml",
        "si-franta-2017",
        "Si",
        "Si, Franta 2017 (crystalline, 300 K)",
        "D. Franta et al., Appl. Surf. Sci. 421, 405 (2017), doi:10.1016/j.apsusc.2017.02.021",
    ),
)


def read_nk(path: Path) -> np.ndarray:
    """Return the ``wavelength_um, n, k`` rows of a "tabulated nk" block."""

    rows: list[list[float]] = []
    in_data = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "data: |":
            in_data = True
            continue
        if not in_data:
            continue
        parts = line.split()
        if len(parts) != 3:
            break
        rows.append([float(part) for part in parts])
    if not rows:
        raise ValueError(f"No tabulated nk data in {path.name}.")
    return np.asarray(rows)


def main(folder: str) -> None:
    for filename, table_id, material, title, citation in DATASETS:
        wavelength_um, n, k = read_nk(Path(folder) / filename).T
        energy, index = np.unique(HC_EV_NM / (wavelength_um * 1000.0), return_index=True)
        table = save_optical_table(
            SHIPPED_DIRECTORY,
            material=material,
            energy_ev=energy,
            delta=1.0 - n[index],
            beta=k[index],
            title=title,
            source=f"{citation}; via {DATABASE}",
            origin="shipped",
            table_id=table_id,
        )
        print(table.id, len(table.energy_ev), "rows, %.4g to %.6g eV" % table.energy_range_ev)


if __name__ == "__main__":
    main(sys.argv[1])
