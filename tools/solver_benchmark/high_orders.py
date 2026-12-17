"""Benchmark full RCWA solves and check complex amplitudes against an NPZ baseline."""

import argparse
from statistics import median
from timeit import repeat

import numpy as np

from grax.solvers import res0, res1, res2
from tests.unit.test_neviere import _blazed_grating, _laminar_grating


def measure(grating, orders, polarization, repeats=5):
    parm = res0(polarization)
    textures, profile = grating.build_textures(300)
    aa = res1(1239.8 / 300, grating.period_nm, textures, orders, np.cos(np.deg2rad(5)), parm)

    def solve():
        return res2(aa, profile, parm)

    result = solve()
    values = np.array([
        value for side in (result.inc_top_reflected, result.inc_top_transmitted)
        for value in (side.amplitude, side.efficiency)
    ])
    return median(repeat(solve, number=1, repeat=repeats)), values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--reference")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    reference = np.load(args.reference) if args.reference else None
    results = {}
    geometries = (_blazed_grating,) if args.fine else (_blazed_grating, _laminar_grating)
    for make in geometries:
        for n in (20, 30, 40, 50):
            for pol in (1, -1):
                key = f"{make.__name__}_{n}_{pol}"
                grating = make()
                if args.fine:
                    grating.x_resolution_nm = 0.5
                    grating.z_resolution_nm = 0.1
                elapsed, values = measure(grating, n, pol, args.repeats)
                results[key] = values
                print(key, round(elapsed * 1000, 2), flush=True)
                if reference is not None:
                    np.testing.assert_allclose(values, reference[key], atol=1e-12, rtol=1e-10)
    np.savez(args.output, **results)


if __name__ == "__main__":
    main()
