"""Parameter-study helpers for RCWA convergence checks."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

from .gratings import BaseGrating
from .optical_checks import apply_optical_tables, check_optical_tables
from .simulation import GratingSimulation
from .simulation.core import normalize_polarization
from .solvers.common import NumbaBackendUnavailableError

__all__ = [
    "ParameterStudyEnergyResult",
    "ParameterStudyResult",
    "ParameterSweepSeries",
    "get_default_parameter_study_ranges",
    "plot_parameter_study",
    "run_parameter_study",
]

LOG_TICK_THRESHOLDS = [10, 1, 0.1, 0.01, 0.001]
LOG_TICK_FORMATS = ["{:.0f}", "{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:.4f}"]


@dataclass
class ParameterSweepSeries:
    """Sweep result for one parameter at one energy.

    Attributes:
        parameter: Swept parameter name.
        values: Tested parameter values.
        efficiencies: Selected-order efficiencies aligned with ``values``.
        errors: Boolean failure mask aligned with ``values``.
        error_messages: Final failure message for each value. Successful points
            contain empty strings.
    """

    parameter: str
    values: np.ndarray
    efficiencies: np.ndarray
    errors: np.ndarray
    error_messages: np.ndarray


@dataclass
class ParameterStudyEnergyResult:
    """Parameter-study result for one photon energy.

    Attributes:
        energy_ev: Photon energy in electronvolts.
        grazing_angle_deg: Fixed grazing angle used for the study.
        sweeps: Sweep results keyed by parameter name.
    """

    energy_ev: float
    grazing_angle_deg: float
    sweeps: dict[str, ParameterSweepSeries]


@dataclass
class ParameterStudyResult:
    """Container returned by :func:`run_parameter_study`.

    Attributes:
        energies_ev: Energies included in the study.
        grazing_angle_deg: Fixed grazing angle used for all energies.
        diffraction_order: Positive diffraction order used for the metric.
        fourier_orders_values: Fourier-order sweep values.
        x_resolution_values: Horizontal discretization sweep values.
        z_resolution_values: Vertical discretization sweep values.
        results: Ordered per-energy study results.
        optical_tables: Record of the optical table used for each material.
    """

    energies_ev: np.ndarray
    grazing_angle_deg: float
    diffraction_order: int
    fourier_orders_values: np.ndarray
    x_resolution_values: np.ndarray
    z_resolution_values: np.ndarray
    results: list[ParameterStudyEnergyResult]
    optical_tables: list[dict[str, object]] = field(default_factory=list)


def get_default_parameter_study_ranges() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return default sweep ranges for the public parameter study.

    Generates logarithmically-spaced discretization values appropriate for
    convergence studies. The ranges cover a wide spectrum from coarse to fine
    discretization to identify the minimum settings needed for convergence.

    Returns:
        Tuple of ``(fourier_orders, x_resolution_nm, z_resolution_nm)`` arrays:
        - fourier_orders: Odd integers from 5 to 25 for Fourier truncation study
        - x_resolution_nm: 10 values from 10.0 to 0.1 nm for x-discretization study
        - z_resolution_nm: 10 values from 10.0 to 0.1 nm for z-discretization study

    Example:
        >>> fourier_vals, x_res, z_res = get_default_parameter_study_ranges()
        >>> print(f"Fourier orders: {fourier_vals}")
        >>> print(f"X resolution range: {x_res[0]:.1f} to {x_res[-1]:.2f} nm")
    """

    return (
        np.arange(5, 26, 2, dtype=int),
        np.geomspace(10.0, 0.1, 10, dtype=float),
        np.geomspace(10.0, 0.1, 10, dtype=float),
    )


def run_parameter_study(
    grating: BaseGrating,
    energies_ev: Sequence[float],
    grazing_angle_deg: float,
    *,
    diffraction_order: int = 1,
    polarization: str = "s",
    fourier_orders_values: Sequence[int] | None = None,
    x_resolution_values: Sequence[float] | None = None,
    z_resolution_values: Sequence[float] | None = None,
    fourier_fixed_x_resolution_nm: float | None = None,
    fourier_fixed_z_resolution_nm: float | None = None,
    x_fixed_fourier_orders: int | None = None,
    x_fixed_z_resolution_nm: float | None = None,
    z_fixed_fourier_orders: int | None = None,
    z_fixed_x_resolution_nm: float | None = None,
    max_retries: int = 2,
    output_dir: str | Path | None = None,
    save_csv: bool = True,
    show_progress: bool = True,
    solver: str = "rcwa",
    solver_options: object | None = None,
    backend: str = "numba",
    progress_callback: Callable[[int, int, "ParameterStudyResult"], None] | None = None,
    sweep_progress_callback: Callable[[int, int, "ParameterStudyResult"], None] | None = None,
    resume: bool = False,
) -> ParameterStudyResult:
    """Run a convergence study across Fourier orders and x/z discretization.

    Executes three independent parameter sweeps for each energy point:
    1. Fourier order convergence study (discretization in periodic direction)
    2. X-resolution study (discretization along grating profile)
    3. Z-resolution study (discretization along layer stack)

    Each sweep uses the user-selected fixed values for the other numerical
    parameters. If no fixed values are supplied, X/Z use the largest sweep
    values and Fourier order uses the smallest sweep value.

    Args:
        grating: Grating used for all simulations.
        energies_ev: Photon energies to study.
        grazing_angle_deg: Fixed grazing angle in degrees.
        diffraction_order: Positive diffraction order used for the metric.
        polarization: Incident polarization. ``"s"`` selects TE (default);
            ``"p"`` selects TM.
        fourier_orders_values: Optional Fourier sweep values. Uses defaults if None.
        x_resolution_values: Optional x-resolution sweep values in nanometers.
            Uses defaults if None.
        z_resolution_values: Optional z-resolution sweep values in nanometers.
            Uses defaults if None.
        max_retries: Maximum retry attempts for a failed simulation point.
        output_dir: Optional directory for CSV exports. Creates subdirectory if needed.
        save_csv: Whether to export per-energy sweep CSV files to output_dir.
        show_progress: Whether to display progress bars during execution.
        solver: Electromagnetic solver used for every point of the study.
            ``"rcwa"`` (default) or ``"neviere"``.
        solver_options: Integration settings for ``solver="neviere"``, as a
            :class:`grax.NeviereOptions` or an equivalent mapping. Ignored by the
            selected solver.
        backend: Fourier coefficient backend selector. ``"numba"`` is the
            default. Previously fixed internally; exposing it here makes a
            convergence study reproducible against the backend it ran on.
        sweep_progress_callback: Optional callback invoked after each simulated
            point in the Fourier, X-resolution, and Z-resolution sweeps. Its
            progress count spans all three sweeps for every requested energy
            and includes a partial result suitable for live plotting.
        resume: Reuse successful point results from
            ``output_dir/parameter_study_checkpoints.jsonl`` when available.

    Returns:
        Structured parameter-study result containing all sweep data and metadata.
        Use :func:`plot_parameter_study` to visualize the results.

    Example:
        >>> grating = grax.LaminarGrating(period_nm=500, duty=0.5, height_nm=100)
        >>> result = run_parameter_study(
        ...     grating=grating,
        ...     energies_ev=[500, 600, 700],
        ...     grazing_angle_deg=5.0,
        ...     diffraction_order=1
        ... )
        >>> plot_parameter_study(result)
    """

    polarization = normalize_polarization(polarization)
    default_fourier, default_x, default_z = get_default_parameter_study_ranges()
    fourier_values = np.asarray(
        default_fourier if fourier_orders_values is None else fourier_orders_values,
        dtype=int,
    )
    x_values = np.asarray(
        default_x if x_resolution_values is None else x_resolution_values,
        dtype=float,
    )
    z_values = np.asarray(
        default_z if z_resolution_values is None else z_resolution_values,
        dtype=float,
    )
    energies = np.asarray(energies_ev, dtype=float)
    table_report = check_optical_tables(grating, energies)
    table_report.raise_if_failed()
    grating = apply_optical_tables(grating, table_report)
    results: list[ParameterStudyEnergyResult] = []
    csv_output_dir = Path(output_dir) if output_dir is not None else None
    default_fourier = int(np.min(fourier_values))
    default_x = float(np.max(x_values))
    default_z = float(np.max(z_values))

    if save_csv and csv_output_dir is not None:
        csv_output_dir.mkdir(parents=True, exist_ok=True)

    progress_total = len(energies) * (len(fourier_values) + len(x_values) + len(z_values))
    progress_bar = tqdm(
        total=progress_total,
        desc="Parameter study",
        disable=not show_progress,
        dynamic_ncols=True,
    )

    completed_points = 0
    checkpoint_path = (
        csv_output_dir / "parameter_study_checkpoints.jsonl"
        if csv_output_dir is not None
        else None
    )
    checkpointed: dict[str, dict[str, object]] = {}
    if resume and checkpoint_path is not None and checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    checkpointed[str(record["point_id"])] = record
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for energy_ev in energies:
        sweeps: dict[str, ParameterSweepSeries] = {}
        for parameter, values in (
            ("fourier_orders", fourier_values),
            ("x_resolution_nm", x_values),
            ("z_resolution_nm", z_values),
        ):
            point_ids = [
                f"E{float(energy_ev):.17g}:{parameter}:{index}:{float(value):.17g}"
                for index, value in enumerate(values)
            ]
            cached = [checkpointed.get(point_id) for point_id in point_ids]
            cached_efficiencies = np.full(values.shape, np.nan, dtype=float)
            cached_errors = np.zeros(values.shape, dtype=bool)
            cached_messages = np.full(values.shape, "", dtype=object)
            for index, record in enumerate(cached):
                if record is not None and resume and bool(record.get("error", False)):
                    checkpointed.pop(point_ids[index], None)
                    continue
                if record is not None and (not resume or not bool(record.get("error", False))):
                    cached_efficiencies[index] = float(record.get("efficiency", np.nan))
                    cached_errors[index] = bool(record.get("error", False))
                    cached_messages[index] = str(record.get("error_message", ""))
                    completed_points += 1
                    progress_bar.update(1)

            def _point_progress(
                partial_sweep: ParameterSweepSeries,
                *,
                _sweeps: dict[str, ParameterSweepSeries] = sweeps,
                _parameter: str = parameter,
                _energy_ev: float = float(energy_ev),
            ) -> None:
                nonlocal completed_points
                completed_points += 1
                progress_bar.update(1)
                _sweeps[_parameter] = partial_sweep
                if sweep_progress_callback is None:
                    return
                partial_energy = ParameterStudyEnergyResult(
                    energy_ev=_energy_ev,
                    grazing_angle_deg=float(grazing_angle_deg),
                    sweeps=dict(_sweeps),
                )
                sweep_progress_callback(
                    completed_points,
                    progress_total,
                    ParameterStudyResult(
                        energies_ev=energies[: len(results) + 1],
                        grazing_angle_deg=float(grazing_angle_deg),
                        diffraction_order=int(diffraction_order),
                        fourier_orders_values=fourier_values,
                        x_resolution_values=x_values,
                        z_resolution_values=z_values,
                        results=[*results, partial_energy],
                    ),
                )

            def checkpoint_progress(
                partial_sweep: ParameterSweepSeries,
                *,
                _point_ids: list[str] = point_ids,
                _energy_ev: float = float(energy_ev),
                _parameter: str = parameter,
                _values: np.ndarray = values,
            ) -> None:
                # Identify the one newly populated point by comparing against the
                # checkpoint state, then append it before publishing progress.
                if checkpoint_path is not None:
                    for index, point_id in enumerate(_point_ids):
                        if point_id in checkpointed:
                            continue
                        if (
                            np.isfinite(partial_sweep.efficiencies[index])
                            or partial_sweep.errors[index]
                        ):
                            record = {
                                "point_id": point_id,
                                "energy_ev": _energy_ev,
                                "parameter": _parameter,
                                "value": float(_values[index]),
                                "efficiency": float(partial_sweep.efficiencies[index]),
                                "error": bool(partial_sweep.errors[index]),
                                "error_message": str(partial_sweep.error_messages[index]),
                            }
                            with checkpoint_path.open("a", encoding="utf-8") as handle:
                                handle.write(json.dumps(record) + "\n")
                                handle.flush()
                            checkpointed[point_id] = record
                            break
                _point_progress(partial_sweep)

            sweeps[parameter] = _run_single_parameter_sweep(
                grating=grating,
                parameter=parameter,
                values=values,
                energy_ev=float(energy_ev),
                grazing_angle_deg=grazing_angle_deg,
                diffraction_order=diffraction_order,
                polarization=polarization,
                max_retries=max_retries,
                solver=solver,
                solver_options=solver_options,
                backend=backend,
                fixed_x_resolution_nm=(
                    default_x
                    if parameter == "z_resolution_nm" and z_fixed_x_resolution_nm is None
                    else z_fixed_x_resolution_nm
                    if parameter == "z_resolution_nm"
                    else fourier_fixed_x_resolution_nm or default_x
                ),
                fixed_z_resolution_nm=(
                    default_z
                    if parameter == "x_resolution_nm" and x_fixed_z_resolution_nm is None
                    else x_fixed_z_resolution_nm
                    if parameter == "x_resolution_nm"
                    else fourier_fixed_z_resolution_nm or default_z
                ),
                fixed_fourier_orders=(
                    default_fourier
                    if parameter == "x_resolution_nm" and x_fixed_fourier_orders is None
                    else x_fixed_fourier_orders
                    if parameter == "x_resolution_nm"
                    else default_fourier
                    if parameter == "z_resolution_nm" and z_fixed_fourier_orders is None
                    else z_fixed_fourier_orders
                    if parameter == "z_resolution_nm"
                    else default_fourier
                ),
                progress_callback=checkpoint_progress,
                initial_efficiencies=cached_efficiencies,
                initial_errors=cached_errors,
                initial_error_messages=cached_messages,
            )
        results.append(
            ParameterStudyEnergyResult(
                energy_ev=float(energy_ev),
                grazing_angle_deg=float(grazing_angle_deg),
                sweeps=sweeps,
            )
        )
        if save_csv and csv_output_dir is not None:
            for parameter, sweep in sweeps.items():
                _write_parameter_study_csv(
                    output_dir=csv_output_dir,
                    energy_ev=float(energy_ev),
                    grazing_angle_deg=float(grazing_angle_deg),
                    sweep=sweep,
                )
        if progress_callback is not None:
            progress_callback(
                len(results),
                len(energies),
                ParameterStudyResult(
                    energies_ev=energies[: len(results)],
                    grazing_angle_deg=float(grazing_angle_deg),
                    diffraction_order=int(diffraction_order),
                    fourier_orders_values=fourier_values,
                    x_resolution_values=x_values,
                    z_resolution_values=z_values,
                    results=list(results),
                ),
            )

    progress_bar.close()

    return ParameterStudyResult(
        energies_ev=energies,
        grazing_angle_deg=float(grazing_angle_deg),
        diffraction_order=int(diffraction_order),
        fourier_orders_values=fourier_values,
        x_resolution_values=x_values,
        z_resolution_values=z_values,
        results=results,
        optical_tables=table_report.records(),
    )


def plot_parameter_study(
    result: ParameterStudyResult,
    *,
    output_filename: str | Path | None = None,
    title: str | None = None,
) -> plt.Figure | None:
    """Plot a parameter study as a grid of energies and swept parameters.

    Creates a publication-ready figure with a 2D grid showing:
    - Rows: Different photon energies
    - Columns: Different swept parameters (Fourier orders, x-resolution, z-resolution)
    - Color: Efficiency values with logarithmic scaling
    - Crosses: Failed simulation points

    The x-axis uses logarithmic scaling for discretization parameters to clearly
    show convergence behavior across orders of magnitude.

    Args:
        result: Study result returned by :func:`run_parameter_study`.
        output_filename: Optional output image path. Saves to file if provided.
        title: Optional figure title.

    Returns:
        The created matplotlib Figure, or ``None`` when saved directly to disk.

    Example:
        >>> result = run_parameter_study(grating, [500, 600, 700], 5.0)
        >>> plot_parameter_study(result, title="Convergence Study")
    """
    import matplotlib.pyplot as plt

    parameter_order = ["fourier_orders", "x_resolution_nm", "z_resolution_nm"]
    column_titles = {
        "fourier_orders": "Fourier Orders",
        "x_resolution_nm": "x Resolution (nm)",
        "z_resolution_nm": "z Resolution (nm)",
    }

    n_rows = len(result.results)
    figure, axes = plt.subplots(
        n_rows,
        len(parameter_order),
        figsize=(5.5 * len(parameter_order), 3.8 * max(n_rows, 1)),
        squeeze=False,
    )

    if title is None:
        title = (
            "Numerical Stability Study: Selected-Order Efficiency "
            f"(grazing={result.grazing_angle_deg:.3f} deg)"
        )
    figure.suptitle(title, fontsize=15, y=0.995)

    # Keep partial/live plots on stable axes. Without explicit limits, a panel
    # with no completed points falls back to Matplotlib's 0–1 range and then
    # jumps when its first point arrives.
    all_efficiencies = np.concatenate(
        [
            sweep.efficiencies[np.isfinite(sweep.efficiencies)]
            for energy_result in result.results
            for sweep in energy_result.sweeps.values()
            if np.any(np.isfinite(sweep.efficiencies))
        ]
    ) if any(
        np.any(np.isfinite(sweep.efficiencies))
        for energy_result in result.results
        for sweep in energy_result.sweeps.values()
    ) else np.asarray([], dtype=float)
    if all_efficiencies.size:
        y_min = float(np.min(all_efficiencies))
        y_max = float(np.max(all_efficiencies))
        y_pad = max((y_max - y_min) * 0.08, max(abs(y_max), 1.0) * 0.02, 1e-6)
        y_limits = (y_min - y_pad, y_max + y_pad)
    else:
        y_limits = None

    sweep_values = {
        "fourier_orders": result.fourier_orders_values,
        "x_resolution_nm": result.x_resolution_values,
        "z_resolution_nm": result.z_resolution_values,
    }

    for row_index, energy_result in enumerate(result.results):
        for col_index, parameter in enumerate(parameter_order):
            axis = axes[row_index, col_index]
            sweep = energy_result.sweeps.get(parameter)
            parameter_values = np.asarray(
                sweep.values if sweep is not None else sweep_values[parameter],
                dtype=float,
            )
            if parameter_values.size:
                lower = float(np.min(parameter_values))
                upper = float(np.max(parameter_values))
                if parameter == "fourier_orders":
                    pad = max((upper - lower) * 0.05, 0.5)
                    axis.set_xlim(lower - pad, upper + pad)
                else:
                    axis.set_xscale("log")
                    axis.set_xlim(lower / 1.05, upper * 1.05)
            if sweep is None:
                axis.set_title(column_titles[parameter])
                axis.set_xlabel(column_titles[parameter])
                if parameter != "fourier_orders":
                    axis.invert_xaxis()
                axis.grid(True, alpha=0.3)
                axis.text(
                    0.02,
                    0.96,
                    f"{energy_result.energy_ev:.1f} eV (pending)",
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=9,
                    bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.65},
                )
                if y_limits is not None:
                    axis.set_ylim(*y_limits)
                continue
            successful_mask = ~sweep.errors & np.isfinite(sweep.efficiencies)
            x_values = sweep.values[successful_mask]
            y_values = sweep.efficiencies[successful_mask]

            if parameter == "fourier_orders":
                axis.plot(x_values, y_values, "o-", linewidth=1.3, markersize=4.0)
            else:
                axis.semilogx(x_values, y_values, "o-", linewidth=1.3, markersize=4.0)
                axis.xaxis.set_major_formatter(
                    _get_log_formatter(float(np.nanmin(sweep.values)), float(np.nanmax(sweep.values)))
                )
                axis.invert_xaxis()

            if np.any(sweep.errors):
                failed_y = np.full(np.count_nonzero(sweep.errors), np.nan, dtype=float)
                if y_values.size > 0:
                    y_min = float(np.nanmin(y_values))
                    y_max = float(np.nanmax(y_values))
                    offset = max((y_max - y_min) * 0.08, max(abs(y_max), 1.0) * 0.02, 1e-6)
                    failed_y.fill(y_min - offset)
                else:
                    failed_y.fill(-0.02)
                axis.scatter(
                    sweep.values[sweep.errors],
                    failed_y,
                    color="red",
                    marker="x",
                    s=40,
                    linewidths=1.5,
                    label="Simulation failed" if row_index == 0 and col_index == 0 else None,
                )
                if y_values.size > 0:
                    axis.set_ylim(bottom=min(float(np.nanmin(failed_y)) * 1.05, float(np.nanmin(y_values))))

            panel_values = y_values[np.isfinite(y_values)]
            if panel_values.size:
                panel_min = float(np.min(panel_values))
                panel_max = float(np.max(panel_values))
                panel_pad = max(
                    (panel_max - panel_min) * 0.12,
                    max(abs(panel_min), abs(panel_max), 1.0) * 1e-4,
                    1e-9,
                )
                axis.set_ylim(panel_min - panel_pad, panel_max + panel_pad)
            elif y_limits is not None:
                axis.set_ylim(*y_limits)

            if row_index == 0:
                axis.set_title(column_titles[parameter])
            if col_index == 0:
                axis.set_ylabel("Efficiency")
            axis.set_xlabel(column_titles[parameter])
            axis.grid(True, alpha=0.3)
            axis.text(
                0.02,
                0.96,
                f"{energy_result.energy_ev:.1f} eV",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.65},
            )

    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])

    if output_filename is not None:
        figure.savefig(output_filename, dpi=150, bbox_inches="tight")
        plt.close(figure)
        return None

    return figure


def _run_single_parameter_sweep(
    *,
    grating: BaseGrating,
    parameter: str,
    values: np.ndarray,
    energy_ev: float,
    grazing_angle_deg: float,
    diffraction_order: int,
    polarization: str,
    max_retries: int,
    solver: str,
    solver_options: object | None,
    backend: str,
    fixed_x_resolution_nm: float,
    fixed_z_resolution_nm: float,
    fixed_fourier_orders: int,
    progress_callback: Callable[[ParameterSweepSeries], None] | None = None,
    initial_efficiencies: np.ndarray | None = None,
    initial_errors: np.ndarray | None = None,
    initial_error_messages: np.ndarray | None = None,
) -> ParameterSweepSeries:
    """Run one parameter sweep for one energy.

    Executes a sequence of simulations varying one discretization parameter
    while holding all others fixed. Implements retry logic for failed points with
    exponential backoff behavior (same parameters retried up to max_retries).

    Args:
        grating: Grating used for all simulations in the sweep.
        parameter: Parameter name to sweep. One of "fourier_orders", "x_resolution_nm",
            or "z_resolution_nm".
        values: Array of parameter values to test.
        energy_ev: Photon energy in electronvolts.
        grazing_angle_deg: Fixed grazing incidence angle in degrees.
        diffraction_order: Positive diffraction order to select.
        max_retries: Maximum retry attempts for failed points.
        fixed_fourier_orders: Fourier orders used when sweeping x/z resolution
            (to isolate discretization effects).

    Returns:
        ParameterSweepSeries containing parameter values, efficiencies, and
        error flags aligned by index.

    Note:
        - Fourier order sweeps use the input grating directly.
        - X/Z resolution sweeps clone the grating with the specified override.
        - Failed points (after all retries) receive NaN efficiency and error=True.
    """

    efficiencies = (
        np.full(values.shape, np.nan, dtype=float)
        if initial_efficiencies is None
        else initial_efficiencies.copy()
    )
    errors = (
        np.zeros(values.shape, dtype=bool)
        if initial_errors is None
        else initial_errors.copy()
    )
    error_messages = (
        np.full(values.shape, "", dtype=object)
        if initial_error_messages is None
        else initial_error_messages.copy()
    )

    for index, value in enumerate(values):
        if np.isfinite(efficiencies[index]) or errors[index]:
            continue
        success = False
        retries = 0
        while not success and retries <= max_retries:
            try:
                if parameter == "fourier_orders":
                    case_grating = _clone_grating_with_overrides(
                        grating,
                        x_resolution_nm=fixed_x_resolution_nm,
                        z_resolution_nm=fixed_z_resolution_nm,
                    )
                    fourier_orders = int(value)
                else:
                    if parameter == "x_resolution_nm":
                        case_grating = _clone_grating_with_overrides(
                            grating,
                            x_resolution_nm=float(value),
                            z_resolution_nm=fixed_z_resolution_nm,
                        )
                    else:
                        case_grating = _clone_grating_with_overrides(
                            grating,
                            x_resolution_nm=fixed_x_resolution_nm,
                            z_resolution_nm=float(value),
                        )
                    fourier_orders = fixed_fourier_orders

                result = GratingSimulation(
                    grating=case_grating,
                    diffraction_order=diffraction_order,
                    fourier_orders=fourier_orders,
                    grazing_angle_deg=grazing_angle_deg,
                    polarization=polarization,
                    backend=backend,
                    solver=solver,
                    solver_options=solver_options,
                ).run_single(energy_ev)
                efficiencies[index] = float(result["efficiency"])
                success = True
            except NumbaBackendUnavailableError:
                # A missing backend affects every point; retrying the scan cannot help.
                raise
            except Exception as error:
                retries += 1
                if retries > max_retries:
                    errors[index] = True
                    error_messages[index] = str(error)
        if progress_callback is not None:
            progress_callback(
                ParameterSweepSeries(
                    parameter=parameter,
                    values=np.asarray(values),
                    efficiencies=efficiencies.copy(),
                    # Unvisited points remain pending rather than being
                    # reported as failed; this keeps them out of live-plot
                    # markers and automatic axis scaling.
                    errors=errors.copy(),
                    error_messages=error_messages.copy(),
                )
            )

    return ParameterSweepSeries(
        parameter=parameter,
        values=np.asarray(values),
        efficiencies=efficiencies,
        errors=errors,
        error_messages=error_messages,
    )


def _clone_grating_with_override(
    grating: BaseGrating,
    parameter: str,
    value: float,
) -> BaseGrating:
    """Return a shallow-copied grating with one discretization override.

    Creates a copy of the grating with a single attribute replaced. Used during
    parameter studies to vary x/z resolution without modifying the original grating.

    Args:
        grating: Original grating to clone.
        parameter: Attribute name to override ("x_resolution_nm" or "z_resolution_nm").
        value: New value for the specified attribute.

    Returns:
        Shallow copy of grating with the specified attribute updated.
    """

    cloned_grating = copy(grating)
    setattr(cloned_grating, parameter, value)
    return cloned_grating


def _clone_grating_with_overrides(
    grating: BaseGrating,
    *,
    x_resolution_nm: float,
    z_resolution_nm: float,
) -> BaseGrating:
    """Return a shallow copy with both numerical resolutions overridden."""

    cloned_grating = copy(grating)
    cloned_grating.x_resolution_nm = x_resolution_nm
    cloned_grating.z_resolution_nm = z_resolution_nm
    return cloned_grating


def _write_parameter_study_csv(
    *,
    output_dir: Path,
    energy_ev: float,
    grazing_angle_deg: float,
    sweep: ParameterSweepSeries,
) -> None:
    """Write one sweep CSV for one energy.

    Exports sweep results to a CSV file with columns: parameter, value,
        efficiency, error, error_message, energy_ev, grazing_angle_deg.
        Failed points (errors=True) have empty efficiency fields.

    Args:
        output_dir: Directory to write the CSV file.
        energy_ev: Photon energy in electronvolts (saved in file).
        grazing_angle_deg: Grazing incidence angle in degrees (saved in file).
        sweep: ParameterSweepSeries with values, efficiencies, and error flags.

    File format:
        parameter,value,efficiency,error,error_message,energy_ev,grazing_angle_deg
        fourier_orders,5,0.823,False,,500.0,5.0
        fourier_orders,7,0.845,False,,500.0,5.0
        fourier_orders,9,,True,synthetic failure,500.0,5.0

    Note:
        Filename format: ``parameter_study_{parameter}_E{energy_ev:.1f}eV.csv``
    """

    csv_path = output_dir / f"parameter_study_{sweep.parameter}_E{energy_ev:.1f}eV.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "parameter",
                "value",
                "efficiency",
                "error",
                "error_message",
                "energy_ev",
                "grazing_angle_deg",
            ]
        )
        for value, efficiency, error, error_message in zip(
            sweep.values,
            sweep.efficiencies,
            sweep.errors,
            sweep.error_messages,
        ):
            writer.writerow(
                [
                    sweep.parameter,
                    value,
                    "" if error else efficiency,
                    bool(error),
                    "" if not error else str(error_message),
                    energy_ev,
                    grazing_angle_deg,
                ]
            )


def _get_log_formatter(x_min: float, x_max: float) -> FuncFormatter:
    """Create a formatter for log axes that preserves decimal labels.

    Constructs a matplotlib FuncFormatter for logarithmic x-axis tick labels
    with custom formatting rules. Uses different precision thresholds to
    display meaningful decimal values while avoiding label clutter.

    Args:
        x_min: Minimum value in the axis range.
        x_max: Maximum value in the axis range.

    Returns:
        FuncFormatter configured with threshold-based formatting rules.
        Uses LOG_TICK_THRESHOLDS and LOG_TICK_FORMATS for label formatting.

    Format thresholds:
        Values >= 10: Show as integers
        Values >= 1: Show with one decimal
        Values >= 0.1: Show with two decimals
        Values >= 0.01: Show with three decimals
        Values < 0.01: Show with four decimals
    """

    from matplotlib.ticker import FuncFormatter

    def formatter(x: float, _: int) -> str:
        if x < min(x_min, x_max) or x > max(x_min, x_max):
            return ""
        for index, threshold in enumerate(LOG_TICK_THRESHOLDS):
            if x >= threshold:
                return LOG_TICK_FORMATS[index].format(x)
        return LOG_TICK_FORMATS[-1].format(x)

    return FuncFormatter(formatter)
