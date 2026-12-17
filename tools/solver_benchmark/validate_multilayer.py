"""Generate all-order complex RCWA data for the validation Cr/C blazed grating."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from grax.solvers import res0, res1, res2
from validation.blazed_multilayer.grating_definition import build_grating, load_reference_table


def calculate(case):
    path, energy, angle, n, dx, dz, pol = case
    grating = build_grating()
    grating.x_resolution_nm = dx
    grating.z_resolution_nm = dz
    textures, profile = grating.build_textures(energy)
    parm = res0(1 if pol == "s" else -1)
    aa = res1(1239.8 / energy, grating.period_nm, textures, n,
              np.cos(np.deg2rad(angle)), parm, _fourier_backend="numba")
    result = res2(aa, profile, parm)
    r, t = result.inc_top_reflected, result.inc_top_transmitted
    assert np.array_equal(r.order, t.order)
    assert np.array_equal(r.order, np.arange(-n, n + 1))
    data = np.array([r.amplitude, r.efficiency, t.amplitude, t.efficiency])
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite output for {case}")
    name = f"{energy:g}_{pol}_{n}_{dx:g}_{dz:g}_{angle:.9f}"
    np.savez(path / name, data=data, order=r.order, angle=angle)
    print(name, r.efficiency[n - 2], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--orders", type=int, default=50)
    parser.add_argument("--dx", type=float, default=0.5)
    parser.add_argument("--dz", type=float, default=0.1)
    parser.add_argument("--energies", type=int, nargs="+",
                        default=[500, 550, 574, 580, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000])
    parser.add_argument("--polarization", choices=["p", "s"], nargs="+", default=["p", "s"])
    parser.add_argument("--cutoff", action="store_true",
                        help="Sample both sides of the first reflected order cutoff.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = load_reference_table().set_index("Energy")
    cases = []
    for energy in args.energies:
        angles = [float(table.loc[energy, "alpha"])]
        if args.cutoff:
            period = build_grating().period_nm
            cutoff = np.rad2deg(np.arccos(1 - 1239.8 / energy / period))
            angles = [cutoff - 1e-5, cutoff + 1e-5]
        for angle in angles:
            for pol in args.polarization:
                cases.append((args.output, energy, angle, args.orders, args.dx, args.dz, pol))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(calculate, cases))


if __name__ == "__main__":
    main()
