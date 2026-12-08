# ruff: noqa: N815
# Energy-axis field keeps the established eV suffix.
"""High-level PGM working-range calculation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from grax.optical_checks import TableReport, apply_optical_tables, check_optical_tables

from .geometry import calculate_working_range
from .optics import calculate_optical_efficiency
from .parameters import SX700Parameters


@dataclass(frozen=True)
class WorkingRangeResult:
    """Energy and CFF axes, geometric maps, and optical maps."""

    energies_eV: np.ndarray
    cff_values: np.ndarray
    geometry: dict[str, np.ndarray]
    optics: dict[str, np.ndarray]
    optical_tables: list[dict[str, object]] = field(default_factory=list)


def run_working_range(parameters: SX700Parameters) -> WorkingRangeResult:
    """Calculate geometry, mirror reflectivity, grating efficiency and throughput."""
    parameters.check_stopped()
    energies, cff_values, geometry = calculate_working_range(parameters)
    parameters.check_stopped()
    parameters, table_report = _with_optical_tables(parameters, energies)
    optics = calculate_optical_efficiency(parameters, energies, cff_values, geometry)
    parameters.check_stopped()
    return WorkingRangeResult(
        energies, cff_values, geometry, optics, optical_tables=table_report.records()
    )


def _with_optical_tables(parameters: SX700Parameters, energies) -> tuple[SX700Parameters, TableReport]:
    """Fix one optical table per material onto the grating and the mirror."""

    targets = [item for item in (parameters.grating, parameters.mirror_stack) if item is not None]
    energy_range = [parameters.energy_min_eV, parameters.energy_max_eV, *np.ravel(energies)]
    report = check_optical_tables(targets, energy_range)
    report.raise_if_failed()
    prepared = copy.copy(parameters)
    for name in ("grating", "mirror_stack"):
        value = getattr(parameters, name)
        if value is not None:
            setattr(prepared, name, apply_optical_tables(value, report))
    return prepared, report
