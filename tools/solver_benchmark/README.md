# solver_benchmark

Reproducible runtime benchmarks for the RCWA and Nevière solvers. Developer
tool, not part of the shipped `grax` package and not imported by it.

```bash
# short serial grid (default: 10 energies, 3 repeats, 1 warm-up)
python tools/solver_benchmark/solver_benchmark.py --points 10

# full multiprocessing monochromator sweep
python tools/solver_benchmark/solver_benchmark.py --multiprocessing
```

Outputs (written to `--output-dir`, default `tools/solver_benchmark/`):

- `solver_runtime_benchmark_<mode>.json` / `.csv` — per-point timing records
- `solver_runtime_<mode>_<difficulty>.png` — median-seconds vs energy per case

## Execution modes measure different things

| mode | what it times |
| --- | --- |
| `serial` | one `grax.run_simulation` call per energy at a **fixed grazing angle** (no theta search) — raw per-solve cost |
| `multiprocessing` | a full **cff-locked monochromator sweep** through `grax.BatchSimulationRunner` — includes theta search and worker scheduling |

The two are not directly comparable; results are kept in separate files and
plots keyed by `execution_mode`.

## Fine-grid RCWA and parallel sweeps

From the repository root, run these with the development dependencies installed.
The benchmarks use test geometries and local optical tables. For a comparison
against another checkout, put its src directory first on PYTHONPATH when
generating the reference. Keep the tests and benchmark scripts the same.

```bash
PYTHONPATH=src:. .venv/bin/python tools/solver_benchmark/high_orders.py /tmp/reference.npz --fine
PYTHONPATH=src:. .venv/bin/python tools/solver_benchmark/high_orders.py /tmp/candidate.npz --fine --reference /tmp/reference.npz
PYTHONPATH=src:. .venv/bin/python tools/solver_benchmark/fine_workers.py /tmp/workers.npz
```

- **High orders** measures the median time of repeated res2 calls after one
  warm-up. It checks complex amplitudes and efficiencies for every reflected
  and transmitted order at 300 eV and 5° grazing incidence. The fine case uses
  a 600 lines/mm gold-coated blazed grating with 0.5 nm lateral and 0.1 nm
  depth spacing. Omit `--fine` for the coarser blazed and laminar profiles.
  Use `--repeats` to change the default five timed solves.
- **Fine workers** times a complete 40-order TM batch on the fine grating
  with 12 angles from 5° to 6.1°. A serial warm-up precedes timing. Each run
  includes pool startup and checks efficiencies against the first run. Use
  `--workers 1 2 4 auto` and `--points` to vary the workload.
- **Patterned sweeps** measures single cases and angle sweeps through
  run_simulation. Run `patterned_sweeps.py --translations` to count cyclically
  equivalent patterns in the blazed test geometries.

## Multilayer numerical validation

Run from the root of this checkout. Set `BASE_SRC` to an exported develop
checkout's src directory and `OUT` to an empty results directory. Each Python
process imports one solver while sharing the validation geometry and optical
tables. Use the same arguments on each side.

```bash
PYTHONPATH="$BASE_SRC:." .venv/bin/python tools/solver_benchmark/validate_multilayer.py "$OUT/base"
PYTHONPATH=src:. .venv/bin/python tools/solver_benchmark/validate_multilayer.py "$OUT/new"
.venv/bin/python tools/solver_benchmark/compare_multilayer.py "$OUT/new" "$OUT/base" "$OUT/errors.csv"
```

The default matrix covers both polarizations at 12 energies for a 60-bilayer
Cr/C grating. Files contain the internal order numbers, grazing angle and
complex reflected and transmitted amplitudes and efficiencies. Public order
+2 maps to internal order −2. The comparison requires matching sets of cases,
finite results and elementwise agreement to atol 1e-12 and rtol 1e-10.

Additional runs use the following arguments in separate directories.

- `--orders 40 --cutoff --energies 1500` brackets the internal +1 vacuum cutoff by 0.00001°.
- `--orders 35 --dx 0.1 --dz 0.01 --energies 580 5976 --polarization p` checks the fine depth grid. For the archived Nevière comparison include 500, 1500, 2896 and 4056 eV too.
- `--energies 574 1500 4000 6000 --polarization p` with either `--orders 60` or `--dx 0.25 --dz 0.05` checks sensitivity to truncation and grid spacing separately.

For an optional archived reference, run
`PYTHONPATH=src:. .venv/bin/python tools/solver_benchmark/reticolo_archive.py ../reticolo/Examples "$OUT/reticolo.csv"`.
This reads the example CSV and optical tables and reconstructs the MATLAB
runner's mesh in NumPy. It does not invoke MATLAB. The supplied runner adds
two layers in each of 120 iterations despite its README describing 60 pairs.
The script evaluates both interpretations at the saved angles. Use
`--orders 50 --pairs 120 --energies 500 3700 5900` on both revisions to check
the higher-order solution on the same mesh. The archive itself has 11 orders.

### Recorded checks on codex/solver-speed

The comparison baseline was develop at `63ac4b9`. The external example files
came from the sibling reticolo checkout at `2adcd30`. These data record
absolute differences in fractional efficiency, not percentages.

| Data | Scope |
| --- | --- |
| [All-order comparisons](multilayer_errors.csv) | Fresh runs of both revisions. All 30 cases passed, including the two 0.01 nm depth cases and four near-cutoff cases. |
| [Fine grid](multilayer_fine_grid.csv) | Maximum reflected efficiency differences over all 71 orders against archived RCWA and Nevière results in validation/blazed_multilayer/results. The mesh spacing was 0.1 nm laterally and 0.01 nm vertically. |
| [Grid and order sensitivity](multilayer_convergence.csv) | TM order +2. The two rightmost columns change the truncation and the spatial grid independently relative to the 50-order, 0.5 by 0.1 nm result. These are sensitivity measurements, not bounds on the error to the continuum limit. |
| [RETICOLO archive](reticolo_comparison.csv) | 28 TM points for each stack interpretation, using the example's own optical tables and 0.1 nm sampling in both directions. The 120-pair reconstruction agrees to six decimal places throughout. |

The archive spans 500 to 5900 eV while the current MATLAB runner specifies
3000 to 5000 eV. The archived results therefore do not establish the exact
historical settings. The current runner's 120-pair loop reproduces the saved
data at the saved angles. The 11-order example checks the ordinary modal path
and the shared propagation code. It does not independently validate the
high-order thin-layer calculation.
