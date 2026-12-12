"""Complete 3DMatch pair-list evaluation with explicit development membership."""

from lad_reg._multiscale import solve as multiscale, implementation_digest


from pathlib import Path
from functools import lru_cache
import sys, json, time, csv, argparse, hashlib

PACKAGE = Path(__file__).resolve().parents[1]
import numpy as np, pandas as pd, open3d as o3d, yaml, small_gicp
from scipy.spatial.transform import Rotation
from lad_reg.comparisons.spectral_fusion import align
from lad_reg.comparisons.spectral_fusion.geometry import relative_error
from lad_reg.comparisons.spectral_fusion.baselines import preprocess
from lad_reg._balanced import solve as register
from lad_reg._solver import solve as proposed
from xicp_adapter import register as xicp

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--max-pairs", type=int, help="Limit the pair list for an installation check")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--population", choices=["all", "non_design", "factorial"], default="all")
ap.add_argument(
    "--methods",
    nargs="+",
    choices=[
        "prior",
        "original",
        "gicp",
        "vgicp",
        "xicp",
        "geometry",
        "joint_map",
        "joint_grouped",
        "ladreg",
        "unadjusted",
        "robust_mutual_map",
        "mutual_map",
        "single_scale",
    ],
)
args = ap.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
out = args.output
dest = out / f"complete_3dmatch_{args.shard}.csv"
trans = out / "complete_3dmatch_transforms"
trans.mkdir(exist_ok=True)
root = args.data_root
design_pairs = json.loads((PACKAGE / "configs/design_pairs.json").read_text())
selection = json.loads((PACKAGE / "configs/factorial_pairs.json").read_text())
variants = {
    "full": (True, True),
    "no_stop": (True, False),
    "no_normal": (False, True),
    "neither": (False, False),
}
cfg = yaml.safe_load((PACKAGE / "configs/indoor_geometry.yaml").read_text())
radii = (
    pd.read_csv(PACKAGE / "configs/indoor_radii.csv")
    .set_index("method")
    .radius.to_dict()
)
radii["geometry"] = radii["joint_map"]
methods = [
    "prior",
    "original",
    "geometry",
    "single_scale",
    "mutual_map",
    "gicp",
    "vgicp",
    "xicp",
    "joint_map",
    "joint_grouped",
    "robust_mutual_map",
    "ladreg",
    "unadjusted",
]
if args.population == "factorial":
    if args.methods:
        ap.error("The factorial population uses the four fixed ablation variants.")
    methods = list(variants)
else:
    methods = args.methods or methods
for name in ["robust_mutual_map", "mutual_map", "single_scale"]:
    radii[name] = 0.4
radii["ladreg"] = radii["unadjusted"] = 0.2
radii.update(dict.fromkeys(variants, 0.2))
regimes = ["nominal", "large_isotropic", "overconfident"]
protocol = {
    "dataset": "all 1623 gt.log entries in eight standard scenes, full fragments",
    "population": args.population,
    "max_pairs": args.max_pairs,
    "development_pairs": 80,
    "evaluation_pairs_excluding_development": 1543,
    "radii_m": radii,
    "methods": methods,
    "regimes": regimes,
    "iterations": 30,
    "seed": "27000 + gt_position + 1000 * sorted_scene_index",
    "sigma_m": 0.01,
    "implementation_sha256": implementation_digest(),
    "source_representation": "complete fragments, 0.03 m voxels, 20-neighbor normals",
    "reference_usage": "controlled initialization and scoring only",
    "failure_policy": "shared prior, explicit failed solve status",
    "shards": args.shards,
}
pp = out / "complete_3dmatch_protocol.json"
if pp.exists():
    assert json.loads(pp.read_text()) == protocol
else:
    pp.write_text(json.dumps(protocol, indent=2))
done = (
    set(
        map(
            tuple,
            pd.read_csv(dest)[["scene", "position", "regime", "method"]].to_numpy(),
        )
    )
    if dest.exists()
    else set()
)
fields = [
    "scene",
    "position",
    "source_id",
    "target_id",
    "development",
    "regime",
    "method",
    "radius",
    "rte",
    "rre",
    "status",
    "solved",
    "ms",
]


@lru_cache(maxsize=24)
def cloud(scene, i):
    raw = np.asarray(
        o3d.io.read_point_cloud(str(root / scene / f"cloud_bin_{i}.ply")).points
    ).copy()
    pc = preprocess(raw, cfg)
    return raw, np.ascontiguousarray(pc.points), np.asarray(pc.normals).copy()


with dest.open("a") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if not done:
        writer.writeheader()
        f.flush()
    ordinal = 0
    for si, scene in enumerate(sorted(design_pairs)):
        lines = (root / f"{scene}-evaluation/gt.log").read_text().splitlines()
        development = set(design_pairs[scene])
        for pos in range(len(lines) // 5):
            if args.population == "factorial" and pos not in selection[scene]:
                continue
            ordinal += 1
            if args.max_pairs is not None and ordinal > args.max_pairs:
                continue
            if args.population == "non_design" and pos in development:
                continue
            if (ordinal - 1) % args.shards != args.shard:
                continue
            if all((scene, pos, r, m) in done for r in regimes for m in methods):
                continue
            ids = list(map(int, lines[5 * pos].split()))
            ref = np.linalg.inv(
                np.array(
                    [
                        [float(x) for x in lines[5 * pos + j].split()]
                        for j in range(1, 5)
                    ]
                )
            )
            raws, s, _ = cloud(scene, ids[0])
            rawt, t, n = cloud(scene, ids[1])
            for regime in regimes:
                std = np.r_[np.deg2rad([2, 2, 2]), [0.15, 0.15, 0.15]]
                delta = (
                    np.random.default_rng(27000 + pos + 1000 * si).normal(size=6)
                    * std
                    * (0.25 if regime == "nominal" else 1)
                )
                E = np.eye(4)
                E[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
                E[:3, 3] = delta[3:]
                P = E @ ref
                C = np.diag(std**2) * (
                    0.01
                    if regime == "overconfident"
                    else (0.0625 if regime == "nominal" else 1)
                )
                for method in methods:
                    key = (scene, pos, regime, method)
                    if key in done:
                        continue
                    radius = radii.get(method, 0.0)
                    cfg["max_corr_distance"] = radius
                    start = time.perf_counter()
                    status = "ok"
                    solved = method != "prior"
                    T = P.copy()
                    try:
                        if method == "prior":
                            pass
                        elif method == "original":
                            o3d.utility.random.seed(27000 + pos + 1000 * si)
                            T = align(
                                raws,
                                rawt,
                                P,
                                P,
                                "unknown",
                                cfg,
                                prediction_covariance=C,
                            ).transformation
                        elif method in ["gicp", "vgicp"]:
                            T = small_gicp.align(
                                t,
                                s,
                                P,
                                registration_type=method.upper(),
                                voxel_resolution=0.03,
                                downsampling_resolution=0.0001,
                                max_correspondence_distance=radius,
                                num_threads=2,
                                max_iterations=30,
                            ).T_target_source
                        elif method == "xicp":
                            T = xicp(s, t, P, radius)
                        elif method in {"ladreg", "unadjusted"} or method in variants:
                            T, diag = multiscale(s, t, n, P, C, voxel_size=.03,
                                sigma=.01, distance=.2, block_width=.48, adjust=method != "unadjusted",
                                normal_filter=variants.get(method, (True, True))[0],
                                cross_region_stop=variants.get(method, (True, True))[1])
                            status = diag["status"]
                            solved = not status.startswith("prior_fallback")
                        elif method in {
                            "robust_mutual_map",
                            "mutual_map",
                            "single_scale",
                        }:
                            T, diag = proposed(
                                s,
                                t,
                                n,
                                P,
                                C,
                                adjust=method == "single_scale",
                                robust_prior=method != "mutual_map",
                                sigma=0.01,
                                distance=radius,
                                block_width=0.48,
                            )
                            status = diag["status"]
                            solved = status == "ok"
                        else:
                            T, diag = register(
                                s,
                                t,
                                n,
                                P,
                                C,
                                mode={
                                    "geometry": "geometry",
                                    "joint_map": "map",
                                    "joint_grouped": "grouped",
                                }[method],
                                sigma=0.01,
                                iterations=30,
                                distance=radius,
                            )
                            status = diag["status"]
                            solved = diag["accepted"]
                        if not np.isfinite(T).all():
                            raise ValueError("nonfinite transform")
                        rte, rre = relative_error(T, ref)
                        if not np.isfinite([rte, rre]).all():
                            raise ValueError("nonfinite metric")
                    except Exception as e:
                        T = P.copy()
                        rte, rre = relative_error(T, ref)
                        status = "prior_fallback:" + type(e).__name__ + ":" + str(e)
                        solved = False
                    ms = 1000 * (time.perf_counter() - start)
                    np.savez_compressed(
                        trans / f"{si}_{pos}_{regime}_{method}.npz",
                        estimate=T,
                        reference=ref,
                        prior=P,
                        covariance=C,
                    )
                    writer.writerow(
                        dict(
                            scene=scene,
                            position=pos,
                            source_id=ids[0],
                            target_id=ids[1],
                            development=pos in development,
                            regime=regime,
                            method=method,
                            radius=radius,
                            rte=rte,
                            rre=rre,
                            status=status,
                            solved=solved,
                            ms=ms,
                        )
                    )
                    f.flush()
                    done.add(key)
            if pos % 20 < args.shards:
                print(scene, pos, "rows", len(done), flush=True)
print("COMPLETE", len(done), flush=True)
