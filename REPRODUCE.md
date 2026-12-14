# Reproduction guide

Run commands at the project root on a 64-bit Linux system with Python 3.11. Use fresh output directories. Inference, score calculation and field replay run on CPU. A GPU is optional for neural controls. To compare stored hashes, keep files byte-for-byte unchanged, including line endings.

## 1. Start with the compact data

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
python src/score.py my-tables
python src/run.py
```

- `verify.py` checks every listed file, split disjointness, row identities and normal-coordinate labels. For the external volumes, use the separate fetcher below.
- `score.py` computes the tables directly from predictions. Compare `my-tables/scores.csv` and `my-tables/controls.csv` with [the saved tables](results/tables). Rows labelled `all` are aggregates. Grouping by force also selects a single width in the main four-profile experiment.
- `run.py` checks 48 × 600 neural predictions and the primary inverse on the 600 ideal test states. The mean surface error should round to **0.242756 mm**.

## 2. Rebuild the primary inverse and simulate readout

```sh
python src/derivatives.py coefficients.npz
python src/fit_inverse.py new-inverse --compare
python src/run.py --inverse new-inverse --full
python src/acquisition.py --predict
python src/second_stream.py --predict
python src/readout_controls.py --networks
```

The derivative script recomputes the field Taylor coefficients and compares them with the supplied geometry coefficients. The fit uses training-site positions, solved depths and magnet motion to build two maps, calibration and conditional and depth estimates. The fit checks five files. The two inference routes accept **only magnetic data** for unknown contacts. Measured load, width, location and indentation are absent from the query.

The full run checks saved adaptive windows. Expect 19,193 localized contacts out of 19,200, of which 18,463 are within 2 mm. The conditional mean rounds to 0.457430 mm. For an independent rebuild from random numbers, `acquisition.py` reproduces absolute readings and baseline subtraction, then checks all five readouts. The second stream uses independent random seeds on the same test sites. Run either script without `--predict` for a fast input-only check.

For external ideal-field queries, give `src/run.py --fields measurements.npy --output prediction.npz` a finite nonzero N × 51 matrix of differential µT/T. The return arrays include surface XYZ, scalar depth, inward XYZ and profile index. Match the geometry, polarity, order and reference frames in [DATA.md](DATA.md).

## 3. Train and compare alternatives

```sh
python src/train.py cpu-control --target surface_xyz --architecture compact --preprocessing raw
python src/train.py all-controls --all
python src/transfer_control.py transfer-refit
python src/compare.py --select
```

For CUDA, install a compatible PyTorch build (the recorded version is in [requirements-cuda.txt](requirements-cuda.txt)) and use `CUDA_VISIBLE_DEVICES=0 python src/train.py gpu-controls --all --cuda`. Expose one device at a time. The full grid uses 12,000 full-batch updates per run. The two targets are surface XYZ and equivalent normal-indentation XYZ. Architectures have one hidden layer of 16, 64 or 140 units, or two hidden layers of 64. Both raw and unit-normalized inputs use training-only scaling. The three seeds are 20261211, 20261212 and 20261213. Development-set scores determine the selected configuration for each target. Inspect [the selections](models/selection.json) and the per-run [training curves](results/curves). Floating-point and backend differences can change fitted parameters. The supplied weights define the reference predictions.

The separate fixed-width transfer comparison uses a 250-site subset of the training pool. For each direction of transfer, 200 sites provide 1 N or 3 N examples with σ = 3 mm. The remaining 50 sites serve as a diagnostic. These runs are distinct from the main grid and the independent 150-site evaluation.

The comparison script reconstructs 20 field-only starts, performs nearest-template and approximate continuous-map inversion, then checks three 147-anchor layouts. Use `--select` to regenerate the training-only selections. The interpolation step has known positions and profile indices. Report its coverage and the blind localization scores separately. The three layouts cover 552, 576 and 576 of 600 states respectively.

## 4. Reintegrate magnetic fields

```sh
python src/field.py --split test --limit 4
python src/field.py --split all --workers 4
python forward/field_test/reproduce.py --mode full --output magnetic-check
```

The field script uses every rigid magnet pose and recomputes the signed fields at orders 48 and 96. The independent 20-state comparison also integrates the pole representation. The same cylinder geometry, reference frames and magnet poses are used for the two field formulations.

## 5. Run the mechanical example

```sh
python -m pip install -r forward/requirements.txt
python forward/replay_forward.py forward --mode check
python forward/replay_forward.py forward --mode replay --output example-replay
python forward/replay_forward.py forward --mode solve --output example-solve
```

The solver needs Linux CPU affinity, a working C++ compiler, NGSolve headers and the LP64 Intel MKL runtime. For the final command, make `libmkl_rt.so.2` available on the library search path or pass `--mkl-library` with its installed path. External runtimes are installed separately. Supply `--cpus 0,1` only if both logical CPUs are available to the process. Without that flag it uses one allowed CPU. Plan for substantial memory and temporary compiler storage. The 335,549-element example has 930,048 reduced unknowns.

- `check` verifies the numerical input manifest.
- `replay` checks a saved state, recomputes its residual, force balance, surface trace and fields, and compares them with the reference.
- `solve` begins at the 1 N equilibrium and advances to 3 N at σ = 3 mm. The reference normal displacement is **0.503279914 mm**. The residual includes weak pressure equations and rotational components. Its combined norm has mixed units.

## 6. Use exact site meshes and states

```sh
python src/fetch_states.py raw --site training_lower_sidewall_01
python src/make_case.py raw training_lower_sidewall_01 3 local-case
python forward/replay_forward.py local-case --mode replay --output local-replay
python forward/replay_forward.py local-case --mode solve --output local-solve
```

Profile IDs 0 through 3 correspond to the four rows in [the load table](DATA.md). Profiles 0–2 start from zero, profile 3 uses the 1 N solution. The replay uses the saved final pose. Solver paths can differ with the numerical environment. Retain any failed residual or field comparison. Use the frozen arrays for the exact benchmark.

Each download is checked against its SHA-256 digest, then the selected members are checked individually. To use a volume downloaded manually, put it directly into `raw/` before running the fetcher. `python src/fetch_states.py raw --all` downloads all 135 volumes, 31,191,995,318 bytes in total, and extracts another roughly 31 GB. The main ZIP alone suffices for Sections 1–5.

## 7. Remesh or run a bounded physical inverse

```sh
python forward/geometry/generate.py fresh-mesh --site training_lower_sidewall_01 --workers 4
python forward/geometry/basis.py fresh-mesh
python forward/inverse/search.py 1 search-check --prepare-only
python forward/inverse/search.py 1 search-output --workers 2
```

The mesh generator needs Gmsh and its system libraries, including GLU. The CAD is [body.brep](forward/geometry/body.brep). Remeshing changes the discretization. A locally refined quadratic grid produced 223,242 elements in a regeneration check versus 223,138 in the supplied grid for the same site. Use its own nodal transfer and bonded mask. Never attach an archived state vector to a different mesh.

The local search runs on the twenty [Hall-only queries](benchmarks/physical/signals.npz). The number selects an observation. Initialization uses the approximate inverse fitted to the training data. Coarse and fine target mesh spacings are 0.30 and 0.15 mm. The search can be expensive. The fine calculation checks the selected candidate and does not select another one. If Gmsh is in a separate environment, pass its Python executable with `--mesh-python`. Use `--mkl-library` for a nondefault library location. Recorded outcomes and paired errors are in [benchmarks/physical](benchmarks/physical).

The [independent mechanical kernels](forward/independent) implement small-strain assembly and finite-stress residual checks. The latter check equilibrium of fixed displacement and pressure arrays. They do not establish the accuracy of a material calibration. Timings in [benchmarks](benchmarks) are observations from specific runs and vary with hardware.
