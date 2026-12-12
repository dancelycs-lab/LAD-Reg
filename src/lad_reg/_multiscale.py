"""Coarse-to-fine registration using one fixed motion measurement."""
import hashlib
from pathlib import Path
import numpy as np
import open3d as o3d
from ._coarse import solve as coarse_solve
from ._fine import solve as fine_solve

PRESETS = {
    "indoor": dict(voxel_size=0.03, distance=0.2, sigma=0.01, block_width=0.48),
    "robot": dict(voxel_size=0.2, distance=1.0, sigma=0.03, block_width=2.0),
}

def implementation_digest():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ["_multiscale.py", "_coarse.py", "_fine.py", "_balanced.py"]:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()

def solve(source, target, normals, prior, covariance, *, voxel_size=0.2,
          sigma=0.03, distance=1.0, block_width=2.0, adjust=True,
          iterations=30, normal_neighbors=20, trace=None,
          normal_filter=True, cross_region_stop=True):
    """Register clouds already preprocessed at the finest input resolution.

    Fine-level input points are retained in their existing order. The original
    prior and covariance are supplied independently at each resolution.
    """
    current = prior.copy()
    diagnostics = []
    for factor in (4, 2, 1):
        clouds = []
        for xyz in (source, target):
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
            if factor > 1:
                pc = pc.voxel_down_sample(voxel_size * factor)
            if len(pc.points) < 20:
                clouds = []
                break
            pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=normal_neighbors))
            clouds.append((np.asarray(pc.points).copy(), np.asarray(pc.normals).copy()))
        stage = []
        if not clouds:
            current = prior.copy()
            diag = dict(status="prior_fallback", iterations=0)
        else:
            (s, sn), (t, tn) = clouds
            fine = factor == 1
            current, diag = (fine_solve if fine else coarse_solve)(
                s, t, tn, prior, covariance, initial=current, adjust=adjust,
                robust_prior=True, sigma=sigma*factor, distance=distance*factor,
                block_width=block_width, iterations=iterations, trace=stage,
                **(dict(
                    source_normals=sn if normal_filter else None,
                    support_mode="gate" if normal_filter else "none",
                    validation="stop" if cross_region_stop else "none",
                ) if fine else {}))
        for entry in stage:
            entry["voxel"] = voxel_size * factor
        if trace is not None:
            trace.extend(stage)
        diagnostics.append(diag)
    return current, dict(status=diagnostics[-1]["status"], stages=diagnostics,
                         iterations=sum(d["iterations"] for d in diagnostics))
