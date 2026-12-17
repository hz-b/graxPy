"""Time serial RCWA cases using repository test geometries.

Run from the repository root with PYTHONPATH=src:. and pass an output
.npz path. Run again with a different source tree on PYTHONPATH and
--reference pointing to the first file to check all reflected orders.
"""

import argparse
from statistics import median
from timeit import repeat

import numpy as np

from grax.simulation import core, run_simulation
from tests.unit.test_profiling import (
    _build_repeating_blazed_multilayer_grating,
    _build_test_blazed_multilayer_grating,
)
from grax.solvers import common
from tests.unit.test_neviere import _blazed_grating, _laminar_grating, _sinusoidal_grating


CASES = (
    (_laminar_grating, 5, "s", 1),
    (_laminar_grating, 20, "p", 1),
    (_blazed_grating, 30, "s", 1),
    (_sinusoidal_grating, 10, "p", 1),
    (_laminar_grating, 10, "p", 10),
    (_blazed_grating, 20, "s", 10),
    (_blazed_grating, 20, "p", 10),
    (_sinusoidal_grating, 10, "s", 10),
    (_blazed_grating, 5, "s", 10),
    (_build_repeating_blazed_multilayer_grating, 5, "p", 10),
)


def benchmark(make, orders, polarization, points):
    grating = make()
    cache = getattr(common, "_cached_inverse", None)

    def reset():
        if hasattr(core, "_angle_cache"):
            core._angle_cache.entry = None
        if cache is not None:
            cache.cache_clear()

    def run():
        return np.array([
            run_simulation(
                grating=grating,
                energy_ev=500 if make is _build_repeating_blazed_multilayer_grating else 300,
                grazing_angle_deg=5 + i * 0.2,
                fourier_orders=orders,
                polarization=polarization,
            ).efficiency_all
            for i in range(points)
        ])

    reset()
    values = run()  # Warm up Numba before measuring.
    elapsed = median(repeat(run, setup=reset, number=1, repeat=5))
    return values, elapsed


def check_translations():
    """Count distinct cyclic sequences of lateral widths and optical indices."""
    for make in (_blazed_grating, _build_test_blazed_multilayer_grating,
                 _build_repeating_blazed_multilayer_grating):
        for fine in (False, True):
            grating = make()
            if fine:
                grating.x_resolution_nm = 1.0
                grating.z_resolution_nm = 0.1
            textures, _ = grating.build_textures(500)
            patterns = set()
            count = 0
            for texture in textures:
                if not isinstance(texture, (list, tuple)):
                    continue
                x, left = texture
                widths = np.diff(np.r_[x, x[0] + grating.period_nm])
                # Each width lies to the right of a boundary. Ignore sub-pm
                # roundoff only in this diagnostic, never in the solver.
                segments = list(zip(np.round(widths, 9), np.roll(left, -1)))
                rotations = (tuple(segments[i:] + segments[:i]) for i in range(len(x)))
                patterns.add(min(rotations))
                count += 1
            print(f"{make.__name__} {fine=} patterned={count} distinct={len(patterns)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?")
    parser.add_argument("--translations", action="store_true")
    parser.add_argument("--reference")
    args = parser.parse_args()
    if args.translations:
        check_translations()
        return
    if not args.output:
        parser.error("provide an output path or --translations")
    reference = np.load(args.reference) if args.reference else None
    results = {}
    for make, orders, polarization, points in CASES:
        key = f"{make.__name__}_{orders}_{polarization}_{points}"
        values, elapsed = benchmark(make, orders, polarization, points)
        results[key] = values
        print(f"{key} {elapsed * 1000:.2f} ms", flush=True)
        if reference is not None:
            np.testing.assert_allclose(values, reference[key], rtol=1e-10, atol=1e-12)
            print(f"  max absolute difference {np.max(np.abs(values - reference[key])):.3g}")
    np.savez(args.output, **results)


if __name__ == "__main__":
    main()
