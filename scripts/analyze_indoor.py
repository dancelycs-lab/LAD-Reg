"""Compute scene-paired intervals and reference-pose conditioning summaries."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

REGIMES = ("nominal", "large_isotropic", "overconfident")


def paired(trials, factorial):
    proposed = "full" if factorial else "ladreg"
    controls = ("no_stop", "no_normal", "neither") if factorial else (
        "single_scale", "joint_map", "robust_mutual_map", "unadjusted"
    )
    rng = np.random.default_rng(20261202 if factorial else 20261201)
    draws = rng.integers(0, 8, size=(10_000, 8))
    output = []
    for regime in REGIMES:
        data = trials[trials.regime.eq(regime)].pivot(
            index=["scene", "position"], columns="method", values=["rte", "success"]
        )
        for control in controls:
            errors = data["rte"][[proposed, control]]
            success = data["success"][[proposed, control]]
            if len(errors) != (128 if factorial else 1623) or errors.isna().any().any():
                raise ValueError(f"Incomplete pair coverage for {regime}/{control}")
            scene_totals = errors.groupby(level="scene").sum().to_numpy()
            if len(scene_totals) != 8:
                raise ValueError("Expected eight test scenes")
            pooled = scene_totals[draws].sum(axis=1)
            ratio = pooled[:, 0] / pooled[:, 1]
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            gains = success[proposed].astype(int) - success[control].astype(int)
            output.append(dict(
                regime=regime, control=control,
                mean_rte_ratio=errors[proposed].sum() / errors[control].sum(),
                scene_bootstrap_lo=lo, scene_bootstrap_hi=hi,
                success_gains=int(gains.gt(0).sum()), success_losses=int(gains.lt(0).sum()),
                scene_mean_improvements=int((scene_totals[:, 0] < scene_totals[:, 1]).sum()),
            ))
    return pd.DataFrame(output)


def conditioning(keys, data_root):
    @lru_cache(maxsize=24)
    def cloud(scene, fragment):
        pc = o3d.io.read_point_cloud(str(data_root / scene / f"cloud_bin_{fragment}.ply"))
        pc = pc.voxel_down_sample(0.03)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=20))
        return np.asarray(pc.points).copy(), np.asarray(pc.normals).copy()

    rows = []
    for scene, group in keys.groupby("scene"):
        gt = (data_root / f"{scene}-evaluation" / "gt.log").read_text().splitlines()
        for pos in group.position.sort_values():
            source_id, target_id = [int(x) for x in gt[5*pos].split()[:2]]
            T = np.linalg.inv(np.array([line.split() for line in gt[5*pos+1:5*pos+5]], dtype=float))
            s, _ = cloud(scene, source_id)
            t, n = cloud(scene, target_id)
            x = s @ T[:3, :3].T + T[:3, 3]
            d, j = cKDTree(t).query(x)
            reverse = cKDTree(x).query(t)[1]
            keep = (d < .2) & (reverse[j] == np.arange(len(s)))
            source_center = s.mean(axis=0)
            center = source_center @ T[:3, :3].T + T[:3, 3]
            extent = max(np.sqrt(np.mean(np.sum((s-source_center)**2, axis=1))), 1e-3)
            normals = n[j[keep]]
            J = np.column_stack((np.cross(x[keep]-center, normals)/extent, normals))
            e = np.linalg.eigvalsh(J.T @ J)
            rows.append(dict(scene=scene, position=pos, correspondences=len(J),
                             lambda_min=e[0], lambda_max=e[-1],
                             condition_ratio=e[0]/e[-1] if e[-1] > 0 else 0.,
                             resolved_rank=int((e > e[-1]*1e-8).sum())))
    scores = pd.DataFrame(rows)
    scores["stratum"] = pd.qcut(scores.condition_ratio, 3, labels=["Weaker", "Intermediate", "Stronger"])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--data-root", type=Path, help="3DMatch root for conditioning analysis")
    args = parser.parse_args()
    trials = pd.read_csv(args.trials, low_memory=False)
    args.output.mkdir(parents=True, exist_ok=True)
    paired(trials, args.factorial).to_csv(args.output/"paired_comparisons.csv", index=False)
    if args.factorial:
        return
    scene = trials.groupby(["regime", "scene", "method"]).rte.mean().unstack("method")
    (scene.ladreg/scene.robust_mutual_map).unstack("regime").to_csv(args.output/"scene_ratios.csv")
    if args.data_root:
        ids = trials[["scene","position"]].drop_duplicates()
        scores = conditioning(ids, args.data_root)
        scores.to_csv(args.output/"geometry_strata_pairs.csv", index=False)
        grouped = trials.merge(scores, on=["scene","position"], validate="many_to_one")
        grouped.groupby(["regime","stratum","method"], observed=True).agg(
            n=("rte","size"), mean_rte_m=("rte","mean"), mean_rre_deg=("rre","mean"),
            success_rate=("success","mean"),
        ).to_csv(args.output/"geometry_strata.csv")


if __name__ == "__main__":
    main()
