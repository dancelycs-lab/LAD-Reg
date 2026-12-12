"""Shared independent-prior, common-deskew local-registration evaluation."""

from lad_reg._multiscale import solve as multiscale, implementation_digest


from pathlib import Path
import sys, json, csv, time, argparse, hashlib

PACKAGE = Path(__file__).resolve().parents[1]
import numpy as np, pandas as pd, small_gicp
from scipy.spatial.transform import Rotation
from lad_reg.comparisons.spectral_fusion.baselines import preprocess
from lad_reg._balanced import solve as register
from lad_reg._solver_ablation import solve as single_scale
from mad_icp.src.pybind.pyvector import VectorEigen3d
from mad_icp.src.pybind.pymadicp import MADicp
from genz_icp.config import load_config
from genz_icp.mapping import get_voxel_hash_map
from genz_icp.registration import Registration

ap = argparse.ArgumentParser()
ap.add_argument("--measurements", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--genz-config", type=Path, required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--stop", type=int, default=None)
args = ap.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
base = args.measurements
dest = out / f"trail_results_{args.shard}.csv"
scans = pd.read_csv(base / "lidar.csv")
args.stop = len(scans) - 1 if args.stop is None else args.stop
prior = np.load(out / "trail_independent_prior.npz")
Ts = prior["transforms"]
Cs = prior["covariances"]
methods = [
    "prior",
    "gicp",
    "vgicp",
    "mad",
    "genz",
    "joint_map",
    "robust_mutual_map",
    "joint_grouped",
    "single_scale",
    "score_gaussian",
    "scalar_information",
    "shuffled_blocks",
    "ladreg",
    "unadjusted",
]
cfg = dict(voxel_size=0.2, min_range=1.0, max_range=80.0, normal_knn=20)
gc = load_config(args.genz_config)
protocol = {
    "frames": [1, args.stop - 1],
    "shards": args.shards,
    "methods": methods,
    "prior": "independent Doppler/gyro prediction; no LiDAR or reference input",
    "common_deskew": "constant angular and translational motion over each scan, from independent prior; points mapped to scan start",
    "voxel_m": 0.2,
    "vgicp_grid_m": 0.2,
    "range_m": [1, 80],
    "max_correspondence_m": 1.0,
    "iterations": 30,
    "sigma_m": 0.03,
    "implementation_sha256": implementation_digest(),
    "failure_policy": "shared prior output, solver failure retained",
    "reference": "not read in this executable",
    "last_scan": "last raw scan excluded because next-interval motion is unavailable",
}
pp = out / "trail_evaluation_protocol.json"
if pp.exists():
    assert json.loads(pp.read_text()) == protocol
else:
    pp.write_text(json.dumps(protocol, indent=2))
done = set()
if dest.exists():
    done = set(map(tuple, pd.read_csv(dest)[["frame", "method"]].to_numpy()))
fields = ["frame", "method", "status", "ms", "n_source", "n_target"] + [
    f"T{r}{c}" for r in range(4) for c in range(4)
]


def cloud(i):
    x = np.load(base / "lidar" / f"{i:06d}.npz")
    xyz = x["xyz"].astype(float)
    timepoint = x["point_time"] * 1e-9
    dt = float(scans.timestamp.iloc[i + 1] - scans.timestamp.iloc[i])
    fraction = np.clip((timepoint - float(scans.timestamp.iloc[i])) / dt, 0, 1.1)
    T = Ts[i]
    angle = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    deskew = (
        Rotation.from_rotvec(fraction[:, None] * angle).apply(xyz)
        + fraction[:, None] * T[:3, 3]
    )
    return preprocess(deskew, cfg)


with dest.open("a") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if not done:
        writer.writeheader()
        f.flush()
    previous_cloud = None
    previous_frame = None
    for i in range(1, min(args.stop, len(scans) - 1)):
        if (i - 1) % args.shards != args.shard:
            continue
        if all((i, m) in done for m in methods):
            continue
        tc = previous_cloud if previous_frame == i - 1 else cloud(i - 1)
        sc = cloud(i)
        previous_cloud = sc
        previous_frame = i
        s = np.ascontiguousarray(sc.points)
        t = np.ascontiguousarray(tc.points)
        n = np.asarray(tc.normals)
        P = Ts[i - 1]
        C = Cs[i - 1]
        for method in methods:
            if (i, method) in done:
                continue
            marker = out / f"trail_active_{args.shard}.json"
            marker.write_text(json.dumps({"frame": i, "method": method}))
            start = time.perf_counter()
            status = "ok"
            T = P.copy()
            try:
                if method == "prior":
                    pass
                elif method in ["gicp", "vgicp"]:
                    T = small_gicp.align(
                        t,
                        s,
                        P,
                        registration_type=method.upper(),
                        voxel_resolution=0.2,
                        downsampling_resolution=0.0001,
                        max_correspondence_distance=1.0,
                        num_threads=2,
                        max_iterations=30,
                    ).T_target_source
                elif method == "mad":
                    solver = MADicp(num_threads=2)
                    solver.setReferenceCloud(VectorEigen3d(t), b_max=0.2, b_min=0.1)
                    solver.setQueryCloud(VectorEigen3d(s), b_max=0.2, b_min=0.1)
                    T = np.asarray(solver.compute(P, icp_iterations=30)).copy()
                elif method == "genz":
                    voxel_map = get_voxel_hash_map(gc)
                    voxel_map.update(t)
                    solver = Registration(
                        max_num_iterations=30,
                        convergence_criterion=gc.registration.convergence_criterion,
                        max_num_threads=2,
                    )
                    T = solver.align_points_to_map(
                        s, voxel_map, P, max_correspondance_distance=1.0, kernel=1.0 / 3
                    )
                elif method in {"ladreg", "unadjusted"}:
                    T, diag = multiscale(s, t, n, P, C, voxel_size=.2,
                        sigma=.03, distance=1., block_width=2., adjust=method == "ladreg")
                    status = diag["status"]
                elif method in {"robust_mutual_map", "single_scale", "score_gaussian",
                                "scalar_information", "shuffled_blocks"}:
                    T, diag = single_scale(
                        s, t, n, P, C,
                        adjust=(False if method == "robust_mutual_map"
                                else "scalar" if method == "scalar_information" else True),
                        robust_prior=method != "score_gaussian",
                        shuffle=method == "shuffled_blocks",
                        sigma=0.03, distance=1.0, block_width=2.0,
                    )
                    status = diag["status"]
                else:
                    T, diag = register(
                        s,
                        t,
                        n,
                        P,
                        C,
                        mode="map" if method == "joint_map" else "grouped",
                        sigma=0.03,
                        iterations=30,
                        distance=1.0,
                    )
                    status = diag["status"]
                if not np.isfinite(T).all():
                    T = P.copy()
                    status = "prior_fallback:nonfinite_output"
            except Exception as e:
                T = P.copy()
                status = "prior_fallback:" + type(e).__name__ + ":" + str(e)
            row = dict(
                frame=i,
                method=method,
                status=status,
                ms=1000 * (time.perf_counter() - start),
                n_source=len(s),
                n_target=len(t),
            )
            row.update({f"T{r}{c}": T[r, c] for r in range(4) for c in range(4)})
            writer.writerow(row)
            f.flush()
            marker.unlink()
        if i % 50 in [0, 1]:
            print("FRAME", i, flush=True)
print("COMPLETE", args.shard, flush=True)
