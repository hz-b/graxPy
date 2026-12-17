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

### Faceted multilayer timing and precision

[Five serial cases](multilayer_speed.csv) use the 60-pair Cr/C reference
grating and its tabulated angles, with 0.1 nm lateral sampling for both
sampled baselines. Times are single macOS arm64 measurements in seconds
from texture construction through res2, after warming the Numba Fourier
kernel. The baselines are develop at c62b3b9 and the same code with only
the grid extended above the crest. Timings vary with hardware and load.

Run `tools/solver_benchmark/multilayer_speed.py output.npz` with the project
Python and the desired source tree and repository root on PYTHONPATH.
Use a distinct output per revision. On the optimized branch also run with
`--sequential` to disable period reuse and with `--refine 2` to halve the
depth step. The NPZ files store reflected efficiency, reflected amplitude,
transmitted efficiency and transmitted amplitude in row order. The seconds
arrays contain preparation and propagation times.

The first six delta columns compare fractional efficiencies against the
half-step analytical calculation at fixed Fourier truncation. They show
the largest absolute difference across all reflected and transmitted
orders and the difference for reflected +2 (array index N−2). The final
two compare period reuse against sequential propagation on identical
geometry. Depth refinement measures sensitivity, not absolute accuracy.

At 1500 eV the crest fix alone was closer for +2 at 0.02 nm. A further
check with `--refine 4` gave 0.29721911 at 0.005 nm, compared with
0.29720805 at 0.02 nm, 0.29721690 at 0.01 nm and 0.29721214 for the
crest fix at 0.02 nm. For this point the analytical 0.01 nm run took
6.49 s versus 16.43 s on develop at 0.02 nm.

### Additional Numba kernels

[Serial timings](multilayer_numba.csv) compare the analytical geometry and
repeated propagation implementation before and after compiling the facet
crossings and fusing elementwise terms in the thin-layer series. Both
versions already use Numba for Fourier coefficients. Dense matrix products
and solves still use NumPy. No fast math or additional threads are enabled.

The same five cases were run three times per version, alternating builds,
with kernel warmup before timing. The speed ratios use per-case medians.
The develop column reuses the original single run at c62b3b9 above. The
last column measures the largest absolute change in any reflected or
transmitted efficiency or complex amplitude relative to the first
pre-optimization run. These figures exclude compilation on first use.

In a separate check, alternating both matrix implementations on each
eligible operator within one solve reduced cumulative thin-series time
from 583 to 377 ms (580 eV), 554 to 353 ms (5976 eV), 514 to 337 ms
(574 eV), and 513 to 338 ms (1500 eV). The 4056 eV case never entered
the fused series. Median texture construction over three alternating
calls was 7.8–9.8 times faster. The five full-solve medians summed to
12.77 s before and 12.82 s after, so these kernel improvements did not
establish an overall speedup over the pre-Numba branch.

### Structured TM inverse and depth sampling

[Eleven numerical comparisons](multilayer_structured.csv) use the same
Cr/C pair count, tabulated angles and 0.1 nm lateral resolution. The
first five rows compare one warmed run to the earlier three-run Numba
median and the original single develop measurement. The last six are
single runs including first-use setup, with no develop measurement.
The laminar case has vertical walls, a 7 nm groove and a 0.67 land fraction.
All reflected and transmitted amplitudes and efficiencies passed against
the previous branch at atol 1e-12 and rtol 1e-10. This checks changes
since the analytical geometry implementation, not continuum convergence.

The structured inverse is used only for the inverse-permittivity
convolution matrix on sufficiently diagonally dominant, contiguous bases
of 62–101 modes. Using it for both TM matrices failed the amplitude check
at high energies. Doubling the depth step inside repeated bilayers changed
efficiencies by up to 3.42e-5, so only constant cross sections are merged.
In the blazed case, matching periodic widths and materials up to cyclic
shifts gave no additional reusable blocks at identical slice thickness.

On macOS arm64, fine_workers.py with 40 orders and two points took 2.44 s
in auto mode before and 1.14 s after avoiding process startup. With eight
points, auto went from 3.09 s to 2.55 s using four workers after calibration.
These are single observations. On spawn platforms the automatic choice
uses the first case to estimate remaining work. Explicit worker settings
remain available for heterogeneous sweeps.
