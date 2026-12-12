"""Position-only evaluation at the independently measured Leica prism."""

from pathlib import Path
import json, argparse
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--measurements", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
out = args.output
base = args.measurements
expected = len(pd.read_csv(base / "lidar.csv")) - 2
d = pd.concat(
    [pd.read_csv(f) for f in sorted(out.glob("trail_results_*.csv"))], ignore_index=True
)
assert (
    len(d) == expected * d.method.nunique()
    and not d.duplicated(["frame", "method"]).any()
)
protocol = json.loads((out / "trail_evaluation_protocol.json").read_text())
assert set(d.method) == set(protocol["methods"]), "Incomplete method population"
d = d.sort_values(["method", "frame"])
scans = pd.read_csv(base / "lidar.csv")
gt = (
    pd.read_csv(base / "reference_prism.csv")
    .sort_values("timestamp")
    .drop_duplicates("timestamp")
)
q = scans.timestamp.to_numpy()
right = np.searchsorted(gt.timestamp, q)
idx = np.clip(right, 1, len(gt) - 1)
gap = gt.timestamp.to_numpy()[idx] - gt.timestamp.to_numpy()[idx - 1]
valid = (right > 0) & (right < len(gt)) & (gap <= 0.2)
ref = np.stack([np.interp(q, gt.timestamp, gt[k]) for k in ["x", "y", "z"]], 1)
ref -= ref[0]
e = json.loads((base / "extrinsics.json").read_text())
BL = e["box_base->livox_lidar"]
BP = e["box_base->prism"]
Rbl = Rotation.from_quat(BL["quaternion_xyzw"]).as_matrix()
prism = Rbl.T @ (np.array(BP["translation"]) - np.array(BL["translation"]))
summaries = []
all_errors = []
for method, g in d.groupby("method"):
    g = g.sort_values("frame")
    frames = g.frame.to_numpy()
    assert np.array_equal(frames, np.arange(1, expected + 1))
    T = np.eye(4)
    positions = []
    for row in g.itertuples(index=False):
        step = np.array(
            [[getattr(row, f"T{r}{c}") for c in range(4)] for r in range(4)]
        )
        assert np.isfinite(step).all()
        T = T @ step
        positions.append(T[:3, :3] @ prism + T[:3, 3])
    X = np.array(positions)
    keep = valid[frames]
    Y = ref[frames]
    xc = X[keep].mean(0)
    yc = Y[keep].mean(0)
    U, sv, Vt = np.linalg.svd((X[keep] - xc).T @ (Y[keep] - yc))
    D = np.eye(3)
    D[-1, -1] = np.linalg.det(U @ Vt)
    R = U @ D @ Vt
    aligned = (X - xc) @ R + yc
    err = np.linalg.norm(aligned - Y, axis=1)
    err[~keep] = np.nan
    j = np.searchsorted(q[frames], q[frames] + 10.0)
    exists = j < len(frames)
    j = np.minimum(j, len(frames) - 1)
    rpe_keep = keep & keep[j] & exists & (q[frames[j]] - q[frames] < 10.15)
    displacement = np.linalg.norm((aligned[j] - aligned) - (Y[j] - Y), axis=1)
    displacement[~rpe_keep] = np.nan
    track = pd.DataFrame(
        {
            "frame": frames,
            "timestamp": q[frames],
            "x": aligned[:, 0],
            "y": aligned[:, 1],
            "z": aligned[:, 2],
            "gt_x": Y[:, 0],
            "gt_y": Y[:, 1],
            "gt_z": Y[:, 2],
            "reference_valid": keep,
            "position_error_m": err,
            "displacement_10s_m": displacement,
        }
    )
    track.to_csv(out / f"trail_trajectory_{method}.csv", index=False)
    summaries.append(
        dict(
            method=method,
            pairs=len(g),
            fallbacks=int(g.status.astype(str).str.startswith("prior_fallback").sum()),
            reference_positions=int(keep.sum()),
            ate_rmse_m=np.sqrt(np.nanmean(err**2)),
            median_position_m=np.nanmedian(err),
            p95_position_m=np.nanquantile(err, 0.95),
            displacement_10s_rmse_m=np.sqrt(np.nanmean(displacement**2)),
            displacement_samples=int(rpe_keep.sum()),
            median_compute_ms=g.ms.median(),
        )
    )
    all_errors.append(track.assign(method=method))
pd.concat(all_errors).to_csv(out / "trail_position_errors.csv", index=False)
s = pd.DataFrame(summaries)
s.to_csv(out / "trail_summary.csv", index=False)
(out / "trail_scoring_protocol.json").write_text(
    json.dumps(
        {
            "reference": "Leica prism positions only",
            "estimated_point": "LiDAR pose mapped to prism with provided rigid extrinsics",
            "alignment": "one rigid SE3 least-squares alignment per complete trajectory; no scale fitting",
            "reference_max_bracket_gap_s": 0.2,
            "reference_extrapolation": False,
            "errors": "position ATE and 10-second aligned global displacement; no rotational accuracy claim",
            "registered_pairs": expected,
            "reference_positions": int(valid[1 : expected + 1].sum()),
            "reference_max_gap_s": float(np.diff(gt.timestamp).max()),
        },
        indent=2,
    )
)
print(s.to_string(index=False))
