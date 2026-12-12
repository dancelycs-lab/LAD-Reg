# LAD-Reg

Motion-assisted point-cloud registration via spatial information regulation. Reciprocal correspondences define a local geometric correction. Residual scores from spatial blocks regulate its directional precision, and a robust full-covariance motion prior enters the same coupled pose update.

## Installation

Python 3.11 is the tested evaluation environment. Install the core registration package with

```bash
pip install -e .
```

## Alignment

```python
import numpy as np
from lad_reg import align

source = np.load("source.npy")
target = np.load("target.npy")
prior = np.load("prior.npy")
covariance = np.load("covariance.npy")
result = align(source, target, prior, covariance, preset="robot")
np.save("aligned_source.npy", result.aligned_source)
np.save("transformation.npy", result.transformation)
```

The transformation maps source coordinates into target coordinates. The positive-definite 6 × 6 covariance uses target-origin left-tangent coordinates, with rotation in radians followed by translation in meters. Coordinate changes require the corresponding adjoint covariance transport.

The default `preset="robot"` uses finest-level voxels of 0.2 m, a 1 m correspondence radius, a 0.03 m residual scale, and 2 m spatial blocks. `preset="indoor"` uses 0.03 m, 0.2 m, 0.01 m, and 0.48 m, respectively. Both presets use voxel, radius, and residual-scale ratios of 4:2:1. Every level retains the original motion mean and covariance. Normal compatibility and complementary-region descent checks are applied at the finest level.

`mode="unadjusted"` retains this hierarchy and the same support checks while disabling spatial information adjustment. `mode="single_scale"` evaluates the single-scale spatial estimator. A `cross_region_stop` status denotes a retained refined pose; it is not a prediction fallback.

```bash
ladreg-align --source source.ply --target target.ply --prior prior.npy \
  --covariance covariance.npy --output registration.npz
```

The command accepts `.npy`, `.npz` with key `xyz`, and Open3D point-cloud formats. Outputs include the transformation, aligned source, and solve status. Insufficient support returns the supplied prior with an explicit fallback status.

The estimator requires a local initial pose. Its adjusted information matrix is not a calibrated posterior covariance, and its spatial partition depends on scale and axis orientation. An incorrect prediction along a direction unobserved by the geometry remains unresolved.

## Comparisons and evaluation

`mode="map"` uses conventional point-to-plane fusion with the same full prior. `mode="robust_map"` retains reciprocal matching and the robust prior without spatial information adjustment. `mode="gaussian_score"` removes prior robustification. `mode="orientation_balance"` supplies the orientation-balanced comparison; `mode="geometry"` removes motion information.

[Evaluation protocols](docs/evaluation.md) cover the 3DMatch pair lists, fine-scale ablation, Isaac Sim route, and TRaIL-Odom trajectories. [Comparison implementations](third_party/README.md) specify pinned upstream revisions and build requirements. Supply the public datasets locally and generate the simulated scans with Isaac Sim 5.1. The controlled-registration and timing summaries use the measurements in [benchmarks](benchmarks/).

```bash
pip install -e '.[dev]'
pytest -q
```
