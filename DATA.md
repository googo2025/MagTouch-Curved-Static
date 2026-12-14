# Data dictionary

## Surface and load convention

The reference surface has radius 20 mm. The cylinder runs from z = 0 to 100 mm and the hemispherical cap reaches z = 120 mm. Its sphere center is (0, 0, 100) mm. The corresponding inner radius is 14 mm. The magnet centers follow radius 17 mm. Each rigid cylindrical magnet is 5 mm in diameter and 1 mm thick. The 155 polarities follow a checkerboard arrangement with 78 positive and 77 negative signs along the stored local axes.

The elastic matrix is a nearly incompressible Neo-Hookean solid. The reference Ecoflex 5 parameterization uses a shear modulus of 0.079 MPa, Poisson ratio of 0.4999 and density of 1,070 kg/m³. The latter enters self-weight diagnostics. The main profiles use a fixed reference geometry for loading. Both the inner wall and basal annulus are fixed. No friction coefficient is fitted.

At surface point q with outward unit normal n, the Gaussian envelope at reference point x is exp(−‖x − q‖² / (2σ²)). The applied traction points inward along each local reference normal. The coefficient is normalized by the surface integral projected onto n so the projected resultant is F. σ specifies the spatial spread in mm. These are prescribed tractions. A rigid indenter, a contact-patch radius and a measured force–depth calibration are outside this model.

| Profile index | F in N | σ in mm |
|---:|---:|---:|
| 0 | 0.1 | 0.5 |
| 1 | 0.4 | 1.5 |
| 2 | 1 | 3 |
| 3 | 3 | 3 |

Each site contributes exactly four consecutive rows in this order. The location lists are disjoint across splits. One split contains all conditions at a given position. The final test comprises 30 distinct sites per region, including a band on each side of the junction.

## Arrays

Load NPZ files using `np.load(path, allow_pickle=False)`. Use the row IDs to join arrays. The split CSV provides a human-readable view of the higher-order fields.

| File or keys | Meaning |
|---|---|
| `data/{training,development,test}.npz` | N = 3,280 / 400 / 600 rows |
| `ids, site, region` | Unique state key, spatial grouping key and surface region |
| `force_N, sigma_mm` | Forward model loading condition |
| `surface_mm, normal` | Reference XYZ and outward normal at the loading center, N × 3 |
| `depth_mm` | Inward displacement δ = −u(q) · n at the surface trace |
| `indented_mm` | Equivalent normal position q − δn. Tangential motion is excluded from this label |
| `field48, field96` | N × 51 signed field changes from 48- and 96-point integration in µT/T |
| `data/motion/{split}.npz` | `ids`, moved centers in mm, N × 155 × 3, and local-to-world frames, N × 155 × 3 × 3 |
| `data/geometry.npz` | Rest magnet centers, frames, polarities, Hall positions, Hall frames and absolute baseline |
| `data/derivatives.npz` | Per-magnet first derivatives J and 15 second-order coefficients H. The five coordinates are three translations and two axial tilts. Diagonal entries of H include the factor 1/2 |
| `data/anchors/*.json` | Three sets of 147 positions selected from the training bank |
| `data/readout.npz` | Differential readings and validity flags for 32 sessions × 600 states |
| `models/inverse` | Two motion-derived field banks, calibration, conditional correction and fitted depth coefficients |
| `models/networks` | Two targets × four network sizes × two input transformations × three seeds |
| `models/transfer` | 36 separate single-force comparison models. Training-only subset in `benchmarks/transfer` |
| `results/{ideal,N16,L32,L64,adaptive,second_noise}.npz` | Surface position, depth, equivalent indented coordinates and estimated profile. Adaptive results also store readout counts, detection and localization flags |
| `results/comparisons.npz` | Predictions, covered masks, spans and reconstructed fields for the comparison methods |

The input order is Hall site 1 X, Y, Z through site 17 X, Y, Z in local axes. Directions are specified in [hall_channels.csv](benchmarks/coordinates/hall_channels.csv). The forward operator returns field change per tesla of magnetic polarization. With J = 1 T its numerical values equal µT. Preserve the signs when projecting world fields onto the local frames.

## Readout and scoring

The conditional MLX90393 scenario uses the [stored configuration](data/readout.json). Reported X, Y, Z reading spreads are 5.541, 5.572 and 9.496 µT, transferred from a different setup. The analog-equivalent variance accounts for the prior quantization contribution. Independent noise is applied to absolute readings before digital quantization. The steps are 1.502, 1.502 and 2.420 µT. There is one shared unloaded reading block per session. This assumption does not capture correlated ambient changes, hysteresis or drift.

N16 uses 16 samples per side. L32 and L64 pool unloaded blocks and use larger groups of loaded samples. Some windows overlap. Adaptive inference requests an average of 29.6925 loaded samples and uses 27.6758 in the selected estimate. Use the requested count for acquisition cost. The independent random stream changes the simulated sensor noise at the same physical positions.

The primary position error is the Euclidean chord between reference surface points. Report depth MAE separately. The ideal run is given a contact. Noisy windows require detection. Use the intersection of `detected` and `localized` for conditional errors and all planned windows for joint success rates. The three neural seeds have separate error arrays. Average their errors after scoring. Positions and profiles are available to the interpolation diagnostics, while blind inverse methods only see the magnetic query and their fitted references.

## Raw volumes

[finite_state_index.json](data/finite_state_index.json) lists every archive name, byte count, SHA-256, split, site IDs and row count. Each archive contains its own SHA256SUMS and one directory per site.

| File | Content |
|---|---|
| `mesh.npz` | Curved quadratic mesh, rigid body owners, free nodes, pressure vertices and rest frames |
| `transfer.npz` | Sparse nodal-to-H1 transformation |
| `fixed_nodes.npz` | Bonded and basal scalar node indices |
| `load_0.npz` through `load_3.npz` | Free displacement in mm, pressure in MPa, nominal and moved centers and rotation frames |

Displacements and rotations of all rigid bodies enter the magnetic calculation. The 51-channel readout alone does not independently observe all mechanical degrees of freedom. For repeatable numerical comparisons use the archived meshes. Independently generated meshes may differ in ordering and element count.
