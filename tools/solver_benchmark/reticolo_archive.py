"""Cross-check the archived RETICOLO CSV under both plausible stack counts."""

import argparse
from pathlib import Path

import numpy as np

from grax.solvers import res0, res1, res2


def mesh(pairs):
    """Match the x/z sampling, vacuum buffer and boundary convention in run_rcwa.m."""
    period = 1e6 / 2400
    left, right = np.tan(np.deg2rad([1.37, 3.25]))
    peak = period / (1 + left / right)
    depth = peak * left
    x = np.linspace(0, period, round(period / 0.1) + 1)
    surface = np.interp(x, [0, peak, period], [0, depth, 0])
    interfaces = np.r_[0, np.cumsum([1.9, 2.9] * pairs)]
    height = depth + interfaces[-1] + 5
    z = np.linspace(height, 0, round(height / 0.1) + 1)
    labels = np.array([1] + [2, 3] * pairs + [0])
    registry = {}
    indices = []
    for h in z:
        row = labels[np.searchsorted(interfaces, h - surface, side="right")]
        jumps = np.flatnonzero(np.diff(row))
        key = (tuple(jumps), tuple(row[jumps]) if len(jumps) else (row[0],))
        indices.append(registry.setdefault(key, len(registry) + 2))
    profile = ([0] + [0.1] * len(z) + [0], [0] + indices + [1])
    return period, x, registry, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--energies", type=int, nargs="+")
    parser.add_argument("--orders", type=int, default=11)
    parser.add_argument("--pairs", type=int, nargs="+", default=[60, 120])
    args = parser.parse_args()
    folder = args.examples / "Simulations/02_Blazed Multilayer 2400L/Results"
    reference = np.loadtxt(folder / "simulation_results.csv", delimiter=",", skiprows=1)
    if args.energies:
        reference = reference[np.isin(reference[:, 0], args.energies)]
        if len(reference) != len(args.energies):
            raise ValueError("Missing or repeated archive energy")
    tables = [np.loadtxt(args.examples / f"Optical_Constants/n_{m}_cxro.txt", skiprows=2 if m == "Si" else 1)
              for m in ("Si", "Cr", "C")]
    parm = res0(-1)
    results = []
    for pairs in args.pairs:
        period, x, registry, profile = mesh(pairs)
        for energy, angle, efficiency, beta in reference:
            materials = [1.0]
            for table in tables:
                e, delta, absorption = table.T
                assert e.min() <= energy <= e.max()
                materials.append(1 - np.interp(energy, e, delta) + 1j * np.interp(energy, e, absorption))
            textures = materials[:2]
            for jumps, labels in registry:
                if jumps:
                    textures.append([x[np.array(jumps) + 1], np.take(materials, labels)])
                else:
                    textures.append(materials[labels[0]])
            aa = res1(1239.8 / energy, period, textures, args.orders, np.cos(np.deg2rad(angle)), parm)
            reflected = res2(aa, profile, parm).inc_top_reflected
            i = np.flatnonzero(reflected.order == -2).item()
            results.append([pairs, energy, angle, efficiency, reflected.efficiency[i],
                            beta, 90 - reflected.theta[i]])
        np.savetxt(args.output, results, delimiter=",", comments="",
                   header="pairs,energy_eV,alpha_deg,archived,grax,archived_beta_deg,grax_beta_deg")


if __name__ == "__main__":
    main()
