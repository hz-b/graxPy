"""Choose the optical data of each material for a whole run and report it.

Every run entry point calls :func:`check_optical_tables` before it starts, so a
run never leaves the data range. One table serves a whole run where one can;
otherwise tables are combined by energy, and the report says so.
The website calls the same function to show the choice and to flag energies.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import copy
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

from .gratings import BaseGrating
from .materials import (
    HENKE,
    MaterialSpec,
    OpticalRangeError,
    henke_energy_range,
    material_energy_range,
    material_label,
)
from .optical_tables import (
    COMBINE_SEPARATOR,
    CombinedTable,
    OpticalTable,
    available_optical_tables,
    combine_tables,
    energies_outside,
    material_key,
)
from .stacks import BaseStack, CustomStack, MultilayerStack, SingleLayerStack


AUTOMATIC_RULE = (
    "Henke if it covers all energies of the run. Otherwise one table that does "
    "(included, then Palik, then yours). If none does, tables are combined by energy "
    "and you are told which serves which range. A table you choose yourself is used alone."
)
HENKE_SOURCE = "B. L. Henke, E. M. Gullikson and J. C. Davis (CXRO) scattering factors"


@dataclass(frozen=True)
class TableOption:
    """One table that could serve a material."""

    id: str
    title: str
    origin: str
    energy_range_ev: tuple[float, float]
    covers: bool


@dataclass(frozen=True)
class TableCheck:
    """The table chosen for one material and whether it covers the run.

    Attributes:
        material: Material name.
        table_id: ``"henke"``, a table id, or ``"dataframe"``/``"xrt"`` for data
            supplied as an object.
        title: Display name of the table.
        source: Citation or provenance text.
        energy_range_ev: Range of the chosen table, ``None`` when unknown.
        requested_range_ev: Lowest and highest energy the run needs.
        energies_outside_ev: Requested energies the table does not cover.
        ok: Whether the run can go ahead with this material.
        message: Explanation when ``ok`` is false.
        density_used: Whether the material density affects the result.
        options: Every table available for this material.
        segments: When tables are combined, what serves which energies:
            ``{"table_id", "title", "energy_range_ev"}`` in order of energy.
    """

    material: str
    table_id: str
    title: str
    source: str
    energy_range_ev: tuple[float, float] | None
    requested_range_ev: tuple[float, float]
    energies_outside_ev: tuple[float, ...]
    ok: bool
    message: str
    density_used: bool
    options: tuple[TableOption, ...] = ()
    table: OpticalTable | None = None
    segments: tuple[dict[str, object], ...] = ()

    @property
    def combined(self) -> bool:
        """Return whether this run takes the material from more than one table."""

        return len(self.segments) > 1

    def record(self) -> dict[str, object]:
        """Return a JSON-compatible record of the table used."""

        return {
            "material": self.material,
            "table_id": self.table_id,
            "title": self.title,
            "source": self.source,
            "energy_range_ev": None if self.energy_range_ev is None else list(self.energy_range_ev),
            "requested_range_ev": list(self.requested_range_ev),
            "density_used": self.density_used,
            **({"segments": [dict(segment) for segment in self.segments]} if self.combined else {}),
        }


@dataclass(frozen=True)
class TableReport:
    """Table choices for every material of a run."""

    checks: tuple[TableCheck, ...]

    @property
    def ok(self) -> bool:
        """Return whether every material is covered."""

        return all(check.ok for check in self.checks)

    @property
    def message(self) -> str:
        """Return the problems found, or an empty string."""

        return " ".join(check.message for check in self.checks if not check.ok)

    @property
    def energies_outside_ev(self) -> tuple[float, ...]:
        """Return every requested energy that some material does not cover."""

        return tuple(sorted({e for check in self.checks for e in check.energies_outside_ev}))

    def records(self) -> list[dict[str, object]]:
        """Return JSON-compatible records of the tables used."""

        return [check.record() for check in self.checks]

    @property
    def failures(self) -> tuple[TableCheck, ...]:
        """Return the checks whose optical data does not fit the run.

        Materials without any optical data are left to the ordinary material
        validation, which explains what is wrong with the input.
        """

        return tuple(
            check for check in self.checks if not check.ok and check.energy_range_ev is not None
        )

    def raise_if_failed(self) -> None:
        """Raise :class:`OpticalRangeError` when optical data does not fit the run."""

        failed = self.failures
        if not failed:
            return
        first = failed[0]
        raise OpticalRangeError(
            " ".join(check.message for check in failed),
            material=first.material,
            table_id=first.table_id,
            energy_range_ev=first.energy_range_ev,
            energies_ev=first.energies_outside_ev,
        )


class _Usage:
    """What one run asks of one material."""

    def __init__(self, material: Any) -> None:
        self.material = material
        self.energies: set[float] = set()
        self.densities: set[float] = set()
        self.explicit: set[str] = set()
        self.tables: dict[str, OpticalTable] = {}
        self.missing_density = False


def map_materials(target: Any, transform: Callable[[Any], Any]) -> Any:
    """Apply a function to every material a grating or stack uses.

    The input is not modified. The same object is returned when nothing changes.

    Args:
        target: Grating, coating stack or single material input.
        transform: Called once per material use.
    """

    if isinstance(target, BaseGrating):
        if target.coating_stack is not None:
            stack = map_materials(target.coating_stack, transform)
            return _with_attributes(target, {"coating_stack": stack})
        changes = {
            "substrate_material": transform(target.substrate_material),
            "layer_material": transform(target.layer_material),
        }
        if target.top_cap_material is not None and target.top_cap_thickness_nm > 0.0:
            changes["top_cap_material"] = transform(target.top_cap_material)
        return _with_attributes(target, changes)

    if isinstance(target, BaseStack):
        changes = {"substrate_material": transform(target.substrate_material)}
        if isinstance(target, MultilayerStack):
            for name in ("material_a", "material_b", "top_material"):
                changes[name] = transform(getattr(target, name))
        elif isinstance(target, CustomStack):
            layers = [
                _replaced_layer(layer, transform(layer.material)) for layer in target.layers_bottom_up
            ]
            if any(new is not old for new, old in zip(layers, target.layers_bottom_up)):
                changes["layers_bottom_up"] = type(target.layers_bottom_up)(layers)
        elif isinstance(target, SingleLayerStack):
            changes["layer_material"] = transform(target.layer_material)
        if target.top_cap_material is not None and target.top_cap_thickness_nm > 0.0:
            changes["top_cap_material"] = transform(target.top_cap_material)
        return _with_attributes(target, changes)

    return transform(target)


def used_materials(target: Any) -> list[Any]:
    """Return every material input a grating, stack or material refers to."""

    found: list[Any] = []

    def collect(material: Any) -> Any:
        found.append(material)
        return material

    map_materials(target, collect)
    return found


def check_optical_tables(
    targets: Any,
    energies_ev: Iterable[float] | float | None = None,
    *,
    choices: Mapping[str, str] | None = None,
    directories: list[str | Path] | None = None,
) -> TableReport:
    """Choose a table for each material of a run and check the energies.

    Args:
        targets: A grating, stack or material, a list of them, or a list of
            simulation cases (mappings with ``grating`` and ``energy_ev``).
        energies_ev: Energies of the run. Not used for cases, which carry their own.
        choices: ``{material name: table id}`` overrides; ``"henke"`` forces Henke.
        directories: Table folders besides the shipped data; defaults to the
            registered ones.

    Returns:
        One :class:`TableCheck` per material. Nothing is raised for energies
        outside the data; call :meth:`TableReport.raise_if_failed`.
    """

    wanted = {material_key(name): table_id for name, table_id in (choices or {}).items() if table_id}
    usages: dict[object, _Usage] = {}
    for target, energies in _requests(targets, energies_ev):
        for material in used_materials(target):
            if isinstance(material, (str, MaterialSpec)):
                name = material if isinstance(material, str) else material.name
                key: object = material_key(name)
            else:
                key = id(material)
            usage = usages.setdefault(key, _Usage(material))
            usage.energies.update(energies)
            if isinstance(material, MaterialSpec):
                if material.density_g_cm3 is None:
                    usage.missing_density = True
                else:
                    usage.densities.add(float(material.density_g_cm3))
                if isinstance(material.table, OpticalTable):
                    usage.explicit.add(material.table.id)
                    usage.tables[material.table.id] = material.table
                elif material.table == HENKE:
                    usage.explicit.add(HENKE)
            elif isinstance(material, str):
                usage.missing_density = True

    checks = []
    for key, usage in usages.items():
        if not usage.energies:
            continue
        if isinstance(key, str):
            checks.append(_check_named(key, usage, wanted.get(key), directories))
        else:
            checks.append(_check_object(usage))
    return TableReport(tuple(checks))


def apply_optical_tables(target: Any, report: TableReport) -> Any:
    """Fix the tables of a report onto a grating, stack or material.

    Materials served by Henke are left as they are, so existing inputs and
    checkpoints are unchanged.
    """

    chosen = {check.material: check.table for check in report.checks if check.table is not None}
    if not chosen:
        return target

    def pin(material: Any) -> Any:
        if isinstance(material, str):
            table = chosen.get(material_key(material))
            if table is not None:
                _warn_combined(material, table)
            return material if table is None else MaterialSpec(material_key(material), table=table)
        if isinstance(material, MaterialSpec):
            table = chosen.get(material_key(material.name))
            if table is None or material.table == table:
                return material
            _warn_combined(material.name, table)
            return dataclasses.replace(material, table=table)
        return material

    return map_materials(target, pin)


def _warn_combined(material: str, table: OpticalTable) -> None:
    """Tell a script that a run takes one material from several tables."""

    if isinstance(table, CombinedTable):
        warnings.warn(
            f"No single optical table for {material} covers this run, so {table.title} are combined.",
            stacklevel=2,
        )


def clamped_by_earlier_versions(
    materials: Iterable[str],
    energies_ev: Iterable[float],
) -> list[dict[str, object]]:
    """List materials that grax 0.6.3 and earlier simulated with wrong constants.

    Those versions silently reused the end value of the Henke data for energies
    outside it.

    Args:
        materials: Material names, material inputs, gratings or stacks of a
            saved result. Materials with their own optical constants are skipped.
        energies_ev: Energies of that result.

    Returns:
        ``{"material", "henke_range_ev", "energies_ev"}`` per affected material,
        with the lowest and highest affected energy.
    """

    energies = [float(value) for value in energies_ev]
    names = []
    for item in materials:
        for material in used_materials(item):
            if isinstance(material, str) and material:
                names.append(material_key(material))
            elif isinstance(material, MaterialSpec) and material.table is None:
                names.append(material_key(material.name))
    affected = []
    for name in dict.fromkeys(names):
        henke_range = henke_energy_range(name)
        outside = [] if henke_range is None else energies_outside(henke_range, energies)
        if outside:
            affected.append(
                {
                    "material": name,
                    "henke_range_ev": list(henke_range),
                    "energies_ev": [min(outside), max(outside)],
                }
            )
    return affected


def prepare_cases(
    cases: Iterable[Mapping[str, Any]],
    *,
    choices: Mapping[str, str] | None = None,
    directories: list[str | Path] | None = None,
) -> tuple[list[Any], TableReport]:
    """Check the cases of a run and fix one table per material onto them.

    Raises:
        OpticalRangeError: If a material has no data for some energy of the run.
    """

    case_list = list(cases)
    report = check_optical_tables(
        [case for case in case_list if _is_case(case)],
        choices=choices,
        directories=directories,
    )
    report.raise_if_failed()
    pinned: dict[int, Any] = {}
    prepared: list[Any] = []
    for case in case_list:
        if not _is_case(case):
            prepared.append(case)
            continue
        grating = case["grating"]
        if id(grating) not in pinned:
            pinned[id(grating)] = apply_optical_tables(grating, report)
        replacement = pinned[id(grating)]
        prepared.append(case if replacement is grating else {**case, "grating": replacement})
    return prepared, report


def _is_case(value: object) -> bool:
    return isinstance(value, Mapping) and "grating" in value and "energy_ev" in value


def _requests(targets: Any, energies_ev: Any) -> list[tuple[Any, list[float]]]:
    """Pair each target with the energies it is simulated at."""

    items = list(targets) if isinstance(targets, (list, tuple)) else [targets]
    if energies_ev is None:
        return [
            (item["grating"], [float(item["energy_ev"])]) for item in items if _is_case(item)
        ]
    if isinstance(energies_ev, (int, float)):
        energies = [float(energies_ev)]
    else:
        energies = [float(value) for value in energies_ev]
    return [(item, energies) for item in items]


def _check_named(
    name: str,
    usage: _Usage,
    choice: str | None,
    directories: list[str | Path] | None,
) -> TableCheck:
    """Choose the table for a material given by name."""

    energies = sorted(usage.energies)
    henke_range = henke_energy_range(name)
    tables = {table.id: table for table in available_optical_tables(name, directories=directories)}
    tables.update(usage.tables)
    ranges: dict[str, tuple[float, float]] = {}
    if henke_range is not None:
        ranges[HENKE] = henke_range
    ranges.update(
        {
            table_id: table.energy_range_ev
            for table_id, table in tables.items()
            if not isinstance(table, CombinedTable)
        }
    )
    options = tuple(
        TableOption(
            id=table_id,
            title="Henke" if table_id == HENKE else tables[table_id].title,
            origin=HENKE if table_id == HENKE else tables[table_id].origin,
            energy_range_ev=energy_range,
            covers=not energies_outside(energy_range, energies),
        )
        for table_id, energy_range in ranges.items()
    )

    def combination(ids: Iterable[str]) -> CombinedTable:
        return combine_tables(
            name, [(table_id, ranges[table_id], tables.get(table_id)) for table_id in ids]
        )

    # Each energy takes the first table that covers it, as a single call would.
    serving = [
        next((key for key, value in ranges.items() if not energies_outside(value, energy)), None)
        for energy in energies
    ]
    uncovered = [energy for energy, key in zip(energies, serving) if key is None]

    explicit = {choice} if choice else usage.explicit
    problem = ""
    selected: str | None = None
    if len(explicit) > 1:
        problem = f"{name} is set to more than one optical table: {', '.join(sorted(explicit))}."
        selected = sorted(explicit)[0]
    elif explicit:
        selected = next(iter(explicit))
        parts = selected.split(COMBINE_SEPARATOR)
        if len(parts) > 1 and selected not in tables and all(part in ranges for part in parts):
            tables[selected] = combination(parts)
        if selected not in ranges and selected not in tables:
            problem = f"The optical table {selected!r} is not available for {name}."
    else:
        selected = next((option.id for option in options if option.covers), None)
        if selected is None and ranges and not uncovered:
            used = set(serving)
            mixed = combination(key for key in ranges if key in used)
            selected = mixed.id
            tables[selected] = mixed

    outside: list[float] = []
    if not ranges and selected not in tables:
        problem = problem or f"There is no optical data for {name}."
    elif selected is None or selected in ranges or selected in tables:
        if selected in tables:
            outside = tables[selected].outside(energies)
        elif selected is not None:
            outside = energies_outside(ranges[selected], energies)
        else:
            # Report the table that comes closest; flag what no table covers.
            missed = {key: len(energies_outside(value, energies)) for key, value in ranges.items()}
            selected = min(missed, key=missed.__getitem__)
            outside = uncovered
        if outside and not problem:
            listing = "; ".join(
                f"{option.title} {option.energy_range_ev[0]:g} to {option.energy_range_ev[1]:g} eV"
                for option in options
            )
            if explicit:
                problem = (
                    f"The chosen table for {name} does not cover "
                    f"{energies[0]:g} to {energies[-1]:g} eV. Available: {listing}."
                )
                if not uncovered:
                    problem += " Automatic combines tables to cover this range."
            else:
                gap = (
                    f"{outside[0]:g} eV" if len(outside) == 1
                    else f"{outside[0]:g} to {outside[-1]:g} eV"
                )
                problem = f"No table for {name} has data at {gap}. Available: {listing}."
    selected = selected or HENKE

    table = tables.get(selected)
    if not problem and table is not None and len(usage.densities) > 1:
        problem = (
            f"{name} uses the measured table {table.title}, which does not depend on density, "
            "so the density cannot be varied."
        )
    uses_henke = selected == HENKE or (isinstance(table, CombinedTable) and table.uses_henke)
    if not problem and uses_henke and usage.missing_density:
        from .materials import _is_packaged_henke_symbol

        if not _is_packaged_henke_symbol(name):
            problem = f"Formula material {name!r} requires a density with the Henke data."

    title = "Henke" if selected == HENKE else (table.title if table else selected)
    source = HENKE_SOURCE if selected == HENKE else (table.source if table else "")
    segments: tuple[dict[str, object], ...] = ()
    if isinstance(table, CombinedTable):
        ids = table.id.split(COMBINE_SEPARATOR)
        pieces = [
            (ids[index], table.parts[index], span) for index, span in table.segments(energies)
        ]
        segments = tuple(
            {
                "table_id": part_id,
                "title": "Henke" if part is None else part.title,
                "energy_range_ev": list(span),
            }
            for part_id, part, span in pieces
        )
        if len(segments) > 1:
            title = "Combined: " + "; ".join(
                f"{segment['title']} from {segment['energy_range_ev'][0]:g} "
                f"to {segment['energy_range_ev'][1]:g} eV"
                for segment in segments
            )
        elif segments:
            title = str(segments[0]["title"])
        source = ". ".join(
            dict.fromkeys(HENKE_SOURCE if part is None else part.source for _, part, _ in pieces)
        )

    return TableCheck(
        material=name,
        table_id=selected,
        title=title,
        source=source,
        energy_range_ev=table.energy_range_ev if table else ranges.get(selected),
        requested_range_ev=(energies[0], energies[-1]),
        energies_outside_ev=tuple(outside),
        ok=not problem,
        message=problem,
        density_used=table is None or (isinstance(table, CombinedTable) and table.uses_henke),
        options=options,
        table=table,
        segments=segments,
    )


def _check_object(usage: _Usage) -> TableCheck:
    """Check a material supplied as a table object rather than by name."""

    material = usage.material
    energies = sorted(usage.energies)
    energy_range = material_energy_range(material)
    outside = [] if energy_range is None else energies_outside(energy_range, energies)
    name = material_label(material)
    kind = "dataframe" if hasattr(material, "columns") else "xrt"
    message = ""
    if outside:
        message = (
            f"The data supplied for {name} covers {energy_range[0]:g} to {energy_range[1]:g} eV, "
            f"not {energies[0]:g} to {energies[-1]:g} eV."
        )
    return TableCheck(
        material=name,
        table_id=kind,
        title="Supplied data",
        source="",
        energy_range_ev=energy_range,
        requested_range_ev=(energies[0], energies[-1]),
        energies_outside_ev=tuple(outside),
        ok=not outside,
        message=message,
        density_used=False,
    )


def _with_attributes(target: Any, changes: Mapping[str, Any]) -> Any:
    """Return a shallow copy with new attribute values, or the target itself."""

    changed = {
        name: value for name, value in changes.items() if value is not getattr(target, name)
    }
    if not changed:
        return target
    # A shallow copy avoids re-running __post_init__, which for some gratings
    # reads files or recomputes geometry.
    clone = copy.copy(target)
    for name, value in changed.items():
        setattr(clone, name, value)
    return clone


def _replaced_layer(layer: Any, material: Any) -> Any:
    return layer if material is layer.material else dataclasses.replace(layer, material=material)


__all__ = [
    "TableCheck",
    "TableOption",
    "TableReport",
    "apply_optical_tables",
    "check_optical_tables",
    "clamped_by_earlier_versions",
    "map_materials",
    "prepare_cases",
    "used_materials",
]
