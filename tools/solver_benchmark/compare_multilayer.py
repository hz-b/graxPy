"""Check order alignment and write a per-case comparison of two validation runs."""

import argparse
import csv
from pathlib import Path

import numpy as np


def compare(candidate, baseline):
    paths = sorted(candidate.glob("*.npz"))
    if not paths or {p.name for p in paths} != {p.name for p in baseline.glob("*.npz")}:
        raise ValueError("Both inputs must contain the same nonempty set of cases.")
    for path in paths:
        energy, pol, n, dx, dz, angle = path.stem.split("_")
        with np.load(path) as actual, np.load(baseline / path.name) as expected:
            for field in ("order", "angle"):
                np.testing.assert_array_equal(actual[field], expected[field])
            a, b = actual["data"], expected["data"]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"Nonfinite values in {path.name}")
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10, err_msg=path.name)
            index = np.flatnonzero(actual["order"] == -2).item()
            yield [energy, pol, n, dx, dz, angle, b[1, index].real, a[1, index].real,
                   *np.max(np.abs(a - b), axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.candidate, args.baseline))
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["energy_eV", "polarization", "orders", "dx_nm", "dz_nm", "grazing_deg",
                         "baseline_plus2", "candidate_plus2", "max_abs_reflected_amplitude_error",
                         "max_abs_reflected_efficiency_error", "max_abs_transmitted_amplitude_error",
                         "max_abs_transmitted_efficiency_error"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
