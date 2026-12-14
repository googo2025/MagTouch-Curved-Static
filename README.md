# MagTouch-Curved-Static

[简体中文](README.zh-CN.md) · [Explore the test surface](https://googo2025.github.io/MagTouch-Curved-Static/) · [Download v2.0.0](https://github.com/googo2025/MagTouch-Curved-Static/releases/tag/v2.0.0) · [Reproduce the results](REPRODUCE.md)

Estimate **where a single contact lands and how far the surface moves inward** from 51 signed magnetic-field changes. The dataset covers a cylinder with a hemispherical cap, an ideally bonded silicone shell, 155 rigid magnetic inclusions and 17 three-axis Hall sites. All contact states and receiver tests are simulated.

The main model fits local magnet motion to the training set, constructs a field map and searches over four load profiles. It estimates a point on the reference surface and a normal indentation. A simulated receiver can request more readings before it returns an estimate. The neural models are comparison methods.

## Try it

The [main ZIP](https://github.com/googo2025/MagTouch-Curved-Static/releases/download/v2.0.0/MagTouch-Curved-Static-v2.0.0.zip) contains the code, split datasets, fitted models, benchmark arrays and a finite-element example. The large per-site volumes are optional for inference. Run the following commands from the extracted project directory with Python 3.11.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
python src/score.py my-tables
python src/run.py
```

Use `python src/run.py --full` to replay the adaptive readout. For your own **known-contact** inputs, supply a NumPy array of shape `(N, 51)` in µT/T ordered by site and local X, Y, Z. The coordinate system and calibration must match [the supplied geometry](benchmarks/coordinates/hall_channels.csv).

```sh
python src/run.py --fields observations.npy --output estimates.npz
```

## Test results

Each of 150 held-out positions has four simulated loads. Each region contributes 30 positions. The table reports Euclidean distance between estimated and reference surface points. Depth error is the absolute error along the surface normal.

| Readout | Scored / planned | Mean position error | P95 | Depth MAE | Detected within 2 mm |
|---|---:|---:|---:|---:|---:|
| Ideal, contact given | 600 / 600 | 0.243 mm | 0.862 mm | 3.49 µm | 595 / 600 |
| Adaptive, simulated noise | 19,193 / 19,200 | 0.457 mm | 1.578 mm | 4.39 µm | 18,463 / 19,200 |

Seven contacts were missed in the adaptive simulation. Another 176 localized windows had position error above 5 mm. The error statistics use localized windows. The last column keeps all planned windows in the denominator. Multiple windows at one site share readings and do not increase spatial coverage.

| Force | Gaussian σ | Scored / planned, adaptive | Mean position error | P95 |
|---:|---:|---:|---:|---:|
| 0.1 N | 0.5 mm | 4,793 / 4,800 | 0.939 mm | 3.793 mm |
| 0.4 N | 1.5 mm | 4,800 / 4,800 | 0.430 mm | 1.367 mm |
| 1 N | 3 mm | 4,800 / 4,800 | 0.244 mm | 0.923 mm |
| 3 N | 3 mm | 4,800 / 4,800 | 0.218 mm | 0.856 mm |

The first two steps change both force and width. Only the final two profiles isolate the effect of force at a fixed width. The simulation assumes a bonded inner wall, a fixed basal annulus, static contact and a specified noise and quantization model. Hardware accuracy, drift, dynamic contacts and generalization to arbitrary pressure profiles remain unverified.

## Data and methods

| Directory | Contents |
|---|---|
| [data](data) | 820 training, 100 development and 150 test sites, each under four profiles. CSV for quick inspection and NPZ for computation |
| [data/motion](data/motion) | Rigid translations expressed as moved centers, and rotation frames for all 155 magnets in each of 4,280 states |
| [models](models) | Fitted inverse, 48 neural controls and 36 separate transfer controls |
| [src](src) | Training, field integration, readout simulation, inference and scoring |
| [forward](forward) | CAD, mesh generator, mechanical and magnetic kernels, representative equilibrium, independent checks and bounded local search |
| [results](results) | Saved predictions, training traces and [score tables](results/tables/scores.csv) |
| [benchmarks](benchmarks) | Supporting numerical comparisons, sensitivities and error arrays |

The [135 volume index](data/finite_state_index.json) maps every site to its exact mesh, constraints, displacement, pressure and magnet motion files. Fetch only the site you need.

```sh
python src/fetch_states.py raw --site training_lower_sidewall_01
```

See [the data dictionary](DATA.md) for units, coordinate conventions, sensor assumptions and benchmark scope. Use [the reproduction guide](REPRODUCE.md) for CPU training, the optional CUDA backend, mechanical solves and integrity checks.

## License

Code is licensed under [MIT](LICENSE). Simulation data, CAD, meshes, results and model weights are licensed under [CC BY 4.0](LICENSE-DATA.txt). Credit **MagTouch-Curved-Static** and link to the [version](https://github.com/googo2025/MagTouch-Curved-Static/releases/tag/v2.0.0) and [license](https://creativecommons.org/licenses/by/4.0/). Indicate any modifications. External dependencies retain their own licenses.
