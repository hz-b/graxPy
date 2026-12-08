"""Pass form inputs to grax's optical-table check and describe the answer.

Which table serves a material and whether it covers an energy is decided by
:mod:`grax.optical_checks`; nothing here repeats that.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import tempfile
from typing import Any

from grax.optical_checks import (
    TableReport,
    apply_optical_tables,
    check_optical_tables,
    prepare_cases,
)
from grax.optical_tables import (
    COMBINE_SEPARATOR,
    OpticalTable,
    add_optical_table,
    available_optical_tables,
    get_optical_table,
    hidden_optical_tables,
    remove_optical_table,
    restore_optical_table,
)
from grax.palik import PALIK_FILES, downloaded_palik_files, fetch_palik

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
TABLE_FIELD_PREFIX = "optical_table__"
ENERGY_FIELDS = (
    "energy_start_ev",
    "energy_stop_ev",
    "energy_ev",
    "study_energy_ev",
    "custom_default_energy_ev",
    "energy_min",
    "energy_max",
    "fixed_energy_ev",
    "energy_min_eV",
    "energy_max_eV",
    "target_energy_ev",
    "energy_scan_min_ev",
    "energy_scan_max_ev",
)


def table_directories(data_dir: str | Path) -> list[Path]:
    """Return the folder of the workspace's own optical tables."""

    return [Path(data_dir) / "materials"]


def workspace_tables(data_dir: str | Path) -> tuple[OpticalTable, ...]:
    """Return the shipped tables and those stored in the workspace."""

    return available_optical_tables(directories=table_directories(data_dir))


def table_values(data_dir: str | Path, table_id: str) -> dict[str, Any]:
    """Return n and k of one table against energy, for plotting."""

    table = get_optical_table(table_id, directories=table_directories(data_dir))
    return {
        "title": table.title,
        "energy_ev": table.energy_ev.tolist(),
        "n": table.n.tolist(),
        "k": table.k.tolist(),
    }


def add_uploaded_table(
    data_dir: str | Path,
    upload: Any,
    *,
    material: str,
    title: str = "",
    source: str = "",
) -> OpticalTable:
    """Store an uploaded file of optical constants as a workspace table."""

    if upload is None or not upload.filename:
        raise ValueError("Choose a file with optical constants.")
    raw = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("The file is larger than 10 MB.")
    name = Path(upload.filename).stem
    with tempfile.TemporaryDirectory() as folder:
        # grax reads files; the upload's own name is not used as a path.
        path = Path(folder) / "upload.txt"
        path.write_bytes(raw)
        return add_optical_table(
            path,
            material,
            table_directories(data_dir)[0],
            title=title.strip() or f"{material.strip()}, {name}",
            source=source.strip(),
        )


def download_palik_tables(
    data_dir: str | Path, names: list[str]
) -> tuple[list[OpticalTable], list[str]]:
    """Download the named Palik files into the workspace.

    Returns:
        The stored tables and one message per file that failed.
    """

    wanted = list(dict.fromkeys(names))
    if not wanted:
        return [], ["Tick at least one Palik material."]
    if len(wanted) > len(PALIK_FILES):
        return [], ["Too many Palik files at once."]
    tables: list[OpticalTable] = []
    errors = []
    for name in wanted:
        try:
            tables.extend(fetch_palik(name, table_directories(data_dir)[0]))
        except (OSError, ValueError) as error:
            errors.append(f"{name}: {error}")
    return tables, errors


def remove_workspace_table(data_dir: str | Path, table_id: str) -> None:
    """Delete one table from the workspace."""

    remove_optical_table(table_id, table_directories(data_dir)[0])


def restore_workspace_table(data_dir: str | Path, table_id: str) -> None:
    """Bring back an included table deleted from the workspace."""

    restore_optical_table(table_id, table_directories(data_dir)[0])


def deleted_included_tables(data_dir: str | Path) -> tuple[OpticalTable, ...]:
    """Return the included tables deleted from the workspace."""

    return hidden_optical_tables(table_directories(data_dir)[0])


def downloaded_palik(data_dir: str | Path) -> set[str]:
    """Return the Palik files the workspace already holds."""

    return downloaded_palik_files(table_directories(data_dir)[0])


def tables_used_by(data_dir: str | Path, manifests: Any) -> list[Path]:
    """Return the files of the workspace tables that saved runs or studies use."""

    used: set[str] = set()
    for manifest in manifests:
        used.update(str(record.get("table_id")) for record in manifest.get("optical_tables") or [])
        used.update(((manifest.get("config") or {}).get("optical_tables") or {}).values())
    used = {part for table_id in used for part in table_id.split(COMBINE_SEPARATOR)}
    folder = table_directories(data_dir)[0]
    return sorted(
        path for path in folder.glob("*.csv") if path.stem in used
    )


def table_choices(form: Mapping[str, Any]) -> dict[str, str]:
    """Return ``{material: table id}`` from the table selectors of a form."""

    choices = {}
    for key in form.keys():
        if key.startswith(TABLE_FIELD_PREFIX):
            value = form.get(key)
            if isinstance(value, list):
                value = value[0] if value else ""
            if str(value or "").strip():
                choices[key[len(TABLE_FIELD_PREFIX):]] = str(value).strip()
    return choices


def recorded_choices(records: Any) -> dict[str, str]:
    """Return the tables recorded for a saved run as table-selector fields."""

    return {
        f"{TABLE_FIELD_PREFIX}{record['material']}": record["table_id"]
        for record in records or []
        if record.get("table_id")
    }


def check_inputs(
    data_dir: str | Path,
    form: Mapping[str, Any],
    targets: Any,
    energies_ev: Any = None,
) -> TableReport:
    """Run the grax check with the form's choices and the workspace tables.

    ``targets`` and ``energies_ev`` are as for ``check_optical_tables``.
    """

    return check_optical_tables(
        targets,
        energies_ev,
        choices=table_choices(form),
        directories=table_directories(data_dir),
    )


def cases_with_tables(data_dir: str | Path, form: Mapping[str, Any], cases: Any) -> list[Any]:
    """Return simulation cases with the chosen tables fixed onto them."""

    return prepare_cases(
        cases, choices=table_choices(form), directories=table_directories(data_dir)
    )[0]


def with_tables(data_dir: str | Path, form: Mapping[str, Any], target: Any, energies_ev: Any) -> Any:
    """Return a grating or stack with the chosen tables fixed onto it."""

    report = check_inputs(data_dir, form, target, energies_ev)
    report.raise_if_failed()
    return apply_optical_tables(target, report)


def report_payload(report: TableReport, form: Mapping[str, Any]) -> dict[str, Any]:
    """Describe a report as JSON for the optical-data panel of a form."""

    failures = report.failures
    outside = sorted({energy for check in failures for energy in check.energies_outside_ev})
    choices = table_choices(form)
    invalid_fields = []
    for name in ENERGY_FIELDS:
        try:
            value = float(str(form.get(name, "")).replace(",", "."))
        except ValueError:
            continue
        if any(math.isclose(value, energy, rel_tol=1e-9) for energy in outside):
            invalid_fields.append(name)
    return {
        "ok": not failures,
        "message": " ".join(check.message for check in failures),
        "energies_outside_ev": outside,
        "invalid_fields": invalid_fields,
        "tables": [
            {
                **check.record(),
                "ok": check.ok,
                "combined": check.combined,
                "choice": choices.get(check.material, ""),
                "options": [
                    {
                        "id": option.id,
                        "title": option.title,
                        "energy_range_ev": list(option.energy_range_ev),
                        "covers": option.covers,
                    }
                    for option in check.options
                ],
            }
            for check in report.checks
        ],
    }


__all__ = [
    "ENERGY_FIELDS",
    "TABLE_FIELD_PREFIX",
    "cases_with_tables",
    "check_inputs",
    "recorded_choices",
    "report_payload",
    "table_choices",
    "table_directories",
    "with_tables",
]
