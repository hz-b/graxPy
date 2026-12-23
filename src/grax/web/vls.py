"""Saved VLS settings and position-resolved outputs for grating runs."""

import csv
from io import StringIO

import numpy as np

from grax.vls import VLS, integrate_orders

from .files import replace_file, write_text_atomically


def law(spec):
    """Read the density law from a saved grating."""
    definition = spec.get("vls_definition", "normal")
    if definition not in ("normal", "ray"):
        raise ValueError("Choose normal coefficients or RAY Standard.")
    constructor = VLS.from_ray_standard if definition == "ray" else VLS
    return constructor(
        spec["period_lpermm"],
        spec["vls_length"],
        *(spec.get(f"vls_n{i}", 0.0) for i in range(1, 7)),
    )


def configure(spec, form):
    """Validate and save optional VLS fields."""
    if form.get("spacing") != "vls":
        return
    if spec["grating_type"] == "afm":
        raise ValueError("Choose an analytical profile for VLS.")
    spec["spacing"] = "vls"
    if form.get("vls_use_design") == "yes":
        spec["vls_use_design"] = "yes"
        spec["vls_length"] = float(form.get("vls_length") or 0)
        spec["vls_definition"] = form.get("vls_definition", "normal")
        inputs = {}
        for key in ("entrance_mm", "exit_mm", "alpha_deg", "energy_ev", "order"):
            field = "vls_design_" + key
            if not str(form.get(field, "")).strip():
                raise ValueError("Complete all VLS design parameters.")
            inputs[key] = spec[field] = float(form[field])
        model = VLS.from_design(spec["period_lpermm"], spec["vls_length"], **inputs)
        values = (
            model.ray_standard if spec["vls_definition"] == "ray" else model.normal_coefficients
        )
        for i, value in enumerate(values, 1):
            spec[f"vls_n{i}"] = value
        law(spec)
        return
    # Store the six input slots verbatim, as in Ray-UI's vlsParameter1..6.
    spec["vls_definition"] = form.get("vls_definition", "normal")
    for field in ("vls_length", *(f"vls_n{i}" for i in range(1, 7))):
        spec[field] = float(form.get(field) or 0)
    law(spec)


def plan(spec, form, sweep):
    """Freeze positions and weights for reproducible checkpoint resume."""
    if spec.get("spacing") != "vls":
        return None
    if sweep is not None or form["workflow"] not in (
        "energy_sweep",
        "fixed_angle",
        "monochromator",
        "constant_deviation",
    ):
        raise ValueError(
            "VLS supports energy, monochromator and constant deviation runs without variations."
        )
    mode = form.get("vls_mode", "single")
    illumination = form.get("vls_light", "uniform")
    profile = None
    if mode == "integrated" and illumination == "custom":
        pairs = [
            row.replace(",", " ").split()
            for row in form.get("vls_profile", "").splitlines()
            if row.strip()
        ]
        if not pairs or any(len(row) != 2 for row in pairs):
            raise ValueError("Enter one position, intensity pair per line.")
        profile = np.asarray(pairs, float).T
    x, w = law(spec).samples(
        mode,
        float(form.get("vls_center") or 0),
        float(form.get("vls_width") or spec["vls_length"]),
        int(form.get("vls_count") or 11),
        illumination,
        float(form.get("vls_sigma") or 0),
        profile,
    )
    return dict(mode=mode, x=x.tolist(), weights=w.tolist())


def outputs(manifest, results, run_dir, order):
    """Write local data before reducing complete groups into the ordinary energy CSVs."""
    plan = manifest["vls"]
    model = law(manifest["grating_spec"])
    x = plan["x"]
    n = len(x)
    rows = sorted(results, key=lambda r: r.case_id)
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "case_id",
            "energy_ev",
            "x_mm",
            "lines_per_mm",
            "period_nm",
            "weight",
            "order",
            "efficiency",
            "angle_deg",
            "status",
        ]
    )
    for r in rows:
        i = int(r.case_id.rsplit("-x", 1)[1])
        density = model.density(x[i])
        for m, e, a in zip(r.orders, r.efficiency_all, r.diffraction_angle_all, strict=True):
            writer.writerow(
                [
                    r.case_id,
                    r.energy_ev,
                    x[i],
                    density,
                    1e6 / density,
                    plan["weights"][i],
                    m,
                    e,
                    a,
                    r.status,
                ]
            )
    write_text_atomically(run_dir / "vls_local.csv", buf.getvalue())
    if len(rows) != manifest["total_points"] or any(r.status != "ok" for r in rows):
        return []
    groups = [rows[i : i + n] for i in range(0, len(rows), n)]
    prefixes = set()
    for group in groups:
        prefix = group[0].case_id.rsplit("-x", 1)[0]
        if prefix in prefixes:
            raise ValueError("Duplicate VLS energy group.")
        prefixes.add(prefix)
        if any(r.case_id != f"{prefix}-x{i:04d}" for i, r in enumerate(group)):
            raise ValueError("Missing or duplicate VLS positions.")
    if n == 1:
        return rows
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    energies = [g[0].energy_ev for g in groups]
    values = np.array([[r.selected_efficiency for r in g] for g in groups])
    if len(set(energies)) == 1:
        ax.plot(x, values[0], "o-")
        ax.set(
            xlabel="Position (mm)",
            ylabel="Efficiency",
            title=f"Order {order} at {energies[0]:g} eV",
        )
    else:
        mesh = ax.pcolormesh(energies, x, values.T, shading="nearest", cmap="viridis")
        fig.colorbar(mesh, ax=ax, label="Efficiency")
        ax.set(
            xlabel="Energy (eV)", ylabel="Position (mm)", title=f"Local efficiency · order {order}"
        )
    scan = plan["mode"] == "scan"
    fig.savefig(run_dir / "vls.tmp.png")
    replace_file(
        run_dir / "vls.tmp.png", run_dir / ("selected_efficiency.png" if scan else "vls_map.png")
    )
    return rows if scan else [integrate_orders(group, plan["weights"]) for group in groups]
