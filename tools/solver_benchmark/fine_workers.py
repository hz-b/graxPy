"""Measure fine-grid angle sweeps, including process startup and data transfer."""

import argparse
from time import perf_counter

import numpy as np

from grax.simulation import BatchSimulationRunner
from tests.unit.test_neviere import _blazed_grating


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--workers", nargs="+", default=["1", "2", "4", "auto"])
    parser.add_argument("--points", type=int, default=12)
    args = parser.parse_args()
    grating = _blazed_grating()
    grating.x_resolution_nm = 0.5
    grating.z_resolution_nm = 0.1
    cases = [
        dict(grating=grating, energy_ev=300, grazing_angle_deg=5 + i * 0.1, polarization="p")
        for i in range(args.points)
    ]
    # Exclude one-time imports and JIT setup while retaining worker startup.
    list(BatchSimulationRunner(fourier_orders=40, max_workers=1).run_cases(cases[:1]))
    outputs = {}
    for workers in args.workers:
        runner = BatchSimulationRunner(
            fourier_orders=40, max_workers="auto" if workers == "auto" else int(workers),
        )
        start = perf_counter()
        results = sorted(runner.run_cases(cases), key=lambda case: case.index)
        elapsed = perf_counter() - start
        assert len(results) == len(cases) and all(case.status == "ok" for case in results)
        values = np.array([case.efficiency_all for case in results])
        if outputs:
            np.testing.assert_allclose(values, next(iter(outputs.values())), atol=1e-12, rtol=1e-10)
        outputs[workers] = values
        print(workers, runner.resolved_max_workers, round(elapsed, 3), flush=True)
        np.savez(args.output, **outputs)


if __name__ == "__main__":
    main()
