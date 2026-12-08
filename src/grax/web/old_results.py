"""Find saved results that an earlier grax computed with clamped optical data.

Runs saved since grax records the tables it used are never affected.
"""

from __future__ import annotations

import logging
from typing import Any

from grax.optical_checks import clamped_by_earlier_versions

from .persistence import build_grating_from_spec
from .plane_mirror import parse_plane_mirror_options, scan_energies
from .plane_mirror_views import _plane_mirror_case_form, _plane_mirror_stack


def _inputs(manifest: dict[str, Any]) -> tuple[list[Any], list[float]]:
    """Return the materials and energies of one saved run or study."""

    workflow = manifest.get("workflow")
    if workflow == "plane_mirror":
        targets, energies = [], []
        for case in manifest.get("cases") or []:
            form = _plane_mirror_case_form(case)
            targets.append(_plane_mirror_stack(form))
            values = scan_energies(parse_plane_mirror_options(form))
            energies.extend((float(values.min()), float(values.max())))
        return targets, energies
    if workflow == "pgm":
        mirror = manifest["mirror_snapshot"]
        stack_case = {"stack": mirror["stack_form"], "scan": {}}
        parameters = manifest["parameters"]
        return (
            [
                build_grating_from_spec(manifest["grating_snapshot"]),
                _plane_mirror_stack(_plane_mirror_case_form(stack_case)),
            ],
            [parameters["energy_min_eV"], parameters["energy_max_eV"]],
        )
    if "stages" in manifest:
        if not any(stage.get("ran_at") for stage in manifest["stages"].values()):
            return [], []
        config = manifest["config"]
        names = [config[key][0] for key in ("material_a", "material_b", "substrate_material")]
        keys = ("target_energy_ev", "energy_scan_min_ev", "energy_scan_max_ev")
        return names, [config[key] for key in keys]
    energies = [case["energy_ev"] for case in manifest.get("cases") or [] if "energy_ev" in case]
    return [build_grating_from_spec(manifest["grating_spec"])], energies


def clamped_in_old_run(manifest: dict[str, Any]) -> list[dict[str, object]]:
    """Return the materials of an old result that were used outside their data."""

    if manifest.get("optical_tables"):
        return []
    try:
        targets, energies = _inputs(manifest)
        return clamped_by_earlier_versions(targets, energies)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OSError):
        # A warning must not stop the page of a result from opening.
        logging.getLogger(__name__).warning(
            "Could not check the optical data of run %s", manifest.get("id"), exc_info=True
        )
        return []


__all__ = ["clamped_in_old_run"]
