import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


def point_plane_jacobian(points, normals):
    # Left perturbation Exp([omega, v]) T: dr/domega = x cross n.
    return np.column_stack((np.cross(points, normals), normals))


def diagnostic(source, target, T, max_distance=1.0, huber=0.1):
    """Compute the scale-normalized point-to-plane information diagnostic."""
    xyz = transform(np.asarray(source.points), T)
    q = np.asarray(target.points)
    n = np.asarray(target.normals)
    dist, idx = cKDTree(q).query(xyz)
    keep = dist < max_distance
    x, y, normals = xyz[keep], q[idx[keep]], n[idx[keep]]
    if len(x) < 6:
        raise ValueError("Insufficient correspondences for diagnostics")
    residual = np.sum(normals * (x - y), axis=1)
    weights = np.minimum(1.0, huber / np.maximum(np.abs(residual), 1e-12))
    center = y.mean(axis=0)
    scale = max(float(np.median(np.linalg.norm(y - center, axis=1))), 1e-6)
    J = point_plane_jacobian(x, normals)
    H = J.T @ (weights[:, None] * J)
    # Centering and scene-scale normalization make the averaged matrix independent of point count.
    Jn = point_plane_jacobian(x - center, normals)
    Jn[:, :3] /= scale
    Hn = Jn.T @ (weights[:, None] * Jn) / weights.sum()
    eig = np.maximum(np.linalg.eigvalsh(Hn)[::-1], 0.0)
    raw_eig = np.maximum(np.linalg.eigvalsh(H)[::-1], 0.0)
    ratio = eig / max(eig[0], 1e-12)
    obs = np.clip((ratio - 0.005) / (0.05 - 0.005), 0, 1)
    stats = dict(
        num_corr=len(x),
        inlier_ratio=float(keep.mean()),
        point_plane_rmse=float(np.sqrt(np.mean(residual**2))),
        scene_scale=scale,
        condition_number=float(eig[0] / max(eig[-1], 1e-12)),
    )
    stats.update({f"lambda{k+1}": float(v) for k, v in enumerate(eig)})
    stats.update({f"raw_lambda{k+1}": float(v) for k, v in enumerate(raw_eig)})
    stats.update({f"obs{k+1}": float(v) for k, v in enumerate(obs)})
    return stats, H, Hn


def relative_error(estimate, reference):
    error = np.linalg.inv(reference) @ estimate
    translation_error = float(np.linalg.norm(error[:3, 3]))
    rotation_error = float(np.rad2deg(Rotation.from_matrix(error[:3, :3]).magnitude()))
    return translation_error, rotation_error
