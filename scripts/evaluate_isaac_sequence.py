from lad_reg._multiscale import solve as multiscale, implementation_digest
from pathlib import Path
import sys, json, csv, time, hashlib, argparse
import numpy as np, pandas as pd, yaml, small_gicp
from scipy.spatial.transform import Rotation
from lad_reg._solver import solve
from lad_reg.comparisons.spectral_fusion.baselines import preprocess
from lad_reg._balanced import solve as conventional
from mad_icp.src.pybind.pyvector import VectorEigen3d
from mad_icp.src.pybind.pymadicp import MADicp
from genz_icp.config import load_config
from genz_icp.mapping import get_voxel_hash_map
from genz_icp.registration import Registration

p = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--capture", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--genz-config", type=Path, required=True)
ap.add_argument("--voxel-size", type=float, choices=[0.2, 0.4], default=0.2)
ap.add_argument("--max-pairs", type=int, choices=range(1, 45), metavar="N",
                help="Limit the route for an installation check.")
args = ap.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
base = args.capture
poses = pd.read_csv(base / "poses.csv").set_index("frame")
cfg = dict(voxel_size=args.voxel_size, min_range=1.0, max_range=50.0, normal_knn=20)
gc = load_config(args.genz_config)
methods = [
    "prior",
    "gicp",
    "vgicp",
    "mad",
    "genz",
    "joint_map",
    "robust_mutual_map",
    "score_gaussian",
    "single_scale",
    "ladreg",
    "unadjusted",
]
protocol_path = out / "protocol.json"
protocol_text = json.dumps(
    dict(
        methods=methods,
        max_pairs=args.max_pairs,
        geometry=cfg,
        prior_seed="100+frame",
        block_width=2.0,
        sigma=0.03,
        radius=1.0,
        iterations=30,
        code_sha256=implementation_digest(),
    ),
    indent=2,
)
if protocol_path.exists():
    assert json.loads(protocol_path.read_text()) == json.loads(protocol_text)
else:
    protocol_path.write_text(protocol_text)


def pose(i):
    row = poses.loc[i]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
    T[:3, 3] = [row.x, row.y, row.z + 1.8]
    return T


fields = ["frame", "regime", "method", "rte", "rre", "success", "status", "ms"]
dest = out / "isaac_results.csv"
done = (
    set(map(tuple, pd.read_csv(dest)[["frame", "regime", "method"]].to_numpy()))
    if dest.exists()
    else set()
)
with dest.open("a") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if not done:
        writer.writeheader()
        f.flush()
    for i in range(1, (args.max_pairs or 44) + 1):
        source = np.load(base / "frames" / f"{i:06d}.npz")["xyz"]
        target = np.load(base / "frames" / f"{i-1:06d}.npz")["xyz"]
        ref = np.linalg.inv(pose(i - 1)) @ pose(i)
        sc = preprocess(source, cfg)
        tc = preprocess(target, cfg)
        s = np.asarray(sc.points)
        t = np.asarray(tc.points)
        n = np.asarray(tc.normals)
        for regime in ["isotropic", "longitudinal_slip", "overconfident"]:
            std = np.r_[np.deg2rad([1, 1, 1]), [0.15, 0.15, 0.15]]
            delta = np.random.default_rng(100 + i).normal(size=6) * std
            if regime == "longitudinal_slip":
                delta *= 0.1
                delta[3] = 0.5
            E = np.eye(4)
            E[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
            E[:3, 3] = delta[3:]
            P = E @ ref
            C = np.diag(std**2) * (0.01 if regime == "overconfident" else 1.0)
            for method in methods:
                if (i, regime, method) in done:
                    continue
                begin = time.perf_counter()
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
                            voxel_resolution=0.4,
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
                        vm = get_voxel_hash_map(gc)
                        vm.update(t)
                        solver = Registration(
                            max_num_iterations=30,
                            convergence_criterion=gc.registration.convergence_criterion,
                            max_num_threads=2,
                        )
                        T = solver.align_points_to_map(
                            s, vm, P, max_correspondance_distance=1.0, kernel=1.0 / 3
                        )
                    elif method in {"ladreg", "unadjusted"}:
                        T, diag = multiscale(s, t, n, P, C, voxel_size=args.voxel_size,
                            sigma=.03, distance=1., block_width=2., adjust=method == "ladreg")
                        status = diag["status"]
                    elif method == "joint_map":
                        T, diag = conventional(
                            s, t, n, P, C, mode="map", sigma=0.03, distance=1.0
                        )
                        status = diag["status"]
                    else:
                        T, diag = solve(
                            s,
                            t,
                            n,
                            P,
                            C,
                            adjust=method != "robust_mutual_map",
                            robust_prior=method != "score_gaussian",
                            sigma=0.03,
                            distance=1.0,
                            block_width=2.0,
                        )
                        status = diag["status"]
                    if not np.isfinite(T).all():
                        raise ValueError("nonfinite transformation")
                except Exception as e:
                    T = P.copy()
                    status = "prior_fallback:" + repr(e)
                rte = float(np.linalg.norm(T[:3, 3] - ref[:3, 3]))
                rre = float(
                    np.rad2deg(
                        Rotation.from_matrix(T[:3, :3] @ ref[:3, :3].T).magnitude()
                    )
                )
                writer.writerow(
                    dict(
                        frame=i,
                        regime=regime,
                        method=method,
                        rte=rte,
                        rre=rre,
                        success=int(rte < 0.2 and rre < 2),
                        status=status,
                        ms=1000 * (time.perf_counter() - begin),
                    )
                )
                f.flush()
                np.savez_compressed(
                    out / f"{i}_{regime}_{method}.npz",
                    estimate=T,
                    reference=ref,
                    prior=P,
                    covariance=C,
                )
        print(i, "/44", flush=True)
print("COMPLETE", flush=True)

trials = pd.read_csv(dest)
counts = trials.groupby(["regime", "method"]).size()
assert len(counts) == 3 * len(methods) and counts.eq(args.max_pairs or 44).all()
assert not trials.duplicated(["frame", "regime", "method"]).any()
trials.groupby(["regime", "method"]).agg(
    n=("rte", "size"), rte=("rte", "mean"), rre=("rre", "mean"),
    success=("success", "mean"),
).to_csv(out / "summary.csv")
