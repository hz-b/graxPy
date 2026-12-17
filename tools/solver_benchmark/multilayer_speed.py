"""Time geometry, Fourier preparation and propagation on the Cr/C reference grating."""

import argparse
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch

import numpy as np

from grax.solvers import rcwa, res0, res1, res2
from validation.blazed_multilayer.grating_definition import build_grating, load_reference_table


def main():
    """Save all orders and separate preparation and propagation timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--refine", type=int, default=1)
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args()
    with (
        patch("grax.solvers.rcwa._repeated_layers", return_value=None)
        if args.sequential else nullcontext()
    ):
        run(args)


def run(args):
    """Benchmark one point at a time without scheduling workers."""
    angles = load_reference_table().set_index("Energy").alpha
    # Warm all compiled kernels before timing. Use the same warmup on develop.
    build_grating().build_textures(580)
    rcwa._thin_layer_matrices(np.eye(41, dtype=complex), 0.01)
    res1(4, 100, [1.0, 0.99], 1, 0.9, res0(-1), _fourier_backend="numba")
    data = {}
    for energy, orders, dz, pol in [
        (580, 35, 0.01, -1),
        (5976, 35, 0.01, -1),
        (574, 50, 0.02, 1),
        (1500, 50, 0.02, -1),
        (4056, 50, 0.02, -1),
    ]:
        g = build_grating()
        g.x_resolution_nm = 0.1
        g.z_resolution_nm = dz / args.refine
        parm = res0(pol)
        key = f"{energy}_{orders}_{pol}"
        start = perf_counter()
        textures, profile = g.build_textures(energy)
        aa = res1(
            1239.8 / energy,
            g.period_nm,
            textures,
            orders,
            np.cos(np.deg2rad(angles[energy])),
            parm,
            _fourier_backend="numba",
        )
        prepared = perf_counter()
        result = res2(aa, profile, parm)
        stop = perf_counter()
        r, t = result.inc_top_reflected, result.inc_top_transmitted
        data[key] = np.array([r.efficiency, r.amplitude, t.efficiency, t.amplitude])
        data[key + "_seconds"] = [prepared - start, stop - prepared]
        print(key, stop - start, prepared - start, r.efficiency[orders - 2], flush=True)
        np.savez(args.output, **data)


if __name__ == "__main__":
    main()
