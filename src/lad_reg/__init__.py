"""Spatial-disagreement registration with robust full-covariance motion information."""

from dataclasses import dataclass
import numpy as np
import open3d as o3d
from ._solver import solve
from ._multiscale import solve as multiscale_solve, PRESETS
from ._balanced import solve as conventional

__version__ = "4.0.0"


@dataclass
class RegistrationResult:
    transformation: np.ndarray
    aligned_source: np.ndarray
    status: str
    used_prior_fallback: bool
    diagnostics: dict


def _points(array, name):
    value = np.asarray(array, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    return value[np.isfinite(value).all(axis=1)]


def _preprocess(points, voxel_size, normal_neighbors, minimum_range, maximum_range):
    ranges = np.linalg.norm(points, axis=1)
    keep = (ranges >= minimum_range) & (ranges <= maximum_range)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[keep]))
    cloud = cloud.voxel_down_sample(voxel_size)
    if len(cloud.points) >= 20:
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(normal_neighbors))
    return cloud


def align(
    source,
    target,
    prior,
    covariance,
    *,
    voxel_size=None,
    normal_neighbors=20,
    maximum_correspondence_distance=None,
    residual_scale=None,
    max_iterations=30,
    block_width=None,
    minimum_range=0.0,
    maximum_range=float("inf"),
    mode="proposed",
    preset="robot",
):
    """Align source to target using a target-frame left-tangent prior covariance.

    Covariance order is [rotation radians, translation meters]. The transformation
    maps source coordinates into target coordinates. A finite fallback preserves
    the supplied prior and is identified by status and used_prior_fallback.
    """
    if preset not in PRESETS:
        raise ValueError("preset must be 'indoor' or 'robot'")
    defaults = PRESETS[preset]
    voxel_size = defaults["voxel_size"] if voxel_size is None else voxel_size
    maximum_correspondence_distance = defaults["distance"] if maximum_correspondence_distance is None else maximum_correspondence_distance
    residual_scale = defaults["sigma"] if residual_scale is None else residual_scale
    block_width = defaults["block_width"] if block_width is None else block_width
    source = _points(source, "source")
    target = _points(target, "target")
    prior = np.asarray(prior, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if prior.shape != (4, 4) or not np.isfinite(prior).all():
        raise ValueError("prior must be a finite 4 x 4 transformation")
    if not np.allclose(prior[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("prior must have homogeneous bottom row [0, 0, 0, 1]")
    rotation = prior[:3, :3]
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0
    ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4, rtol=0):
        raise ValueError(
            "prior rotation must belong to SO(3) within 1e-4 numerical tolerance"
        )
    if (
        covariance.shape != (6, 6)
        or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-8)
    ):
        raise ValueError("covariance must be a finite symmetric 6 x 6 matrix")
    if np.linalg.eigvalsh(covariance).min() <= 0:
        raise ValueError("covariance must be positive definite")
    positive = [
        voxel_size,
        maximum_correspondence_distance,
        residual_scale,
        block_width,
    ]
    if not np.isfinite(positive).all() or min(positive) <= 0:
        raise ValueError(
            "Voxel, correspondence, residual, and block scales must be positive"
        )
    if (
        not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
        or not isinstance(normal_neighbors, (int, np.integer))
        or normal_neighbors < 3
    ):
        raise ValueError(
            "Positive integer iterations and at least three normal neighbors required"
        )
    if not (0 <= minimum_range < maximum_range):
        raise ValueError("Range limits must satisfy 0 <= minimum < maximum")
    if mode not in {
        "proposed",
        "unadjusted",
        "single_scale",
        "map",
        "geometry",
        "robust_map",
        "gaussian_score",
        "orientation_balance",
    }:
        raise ValueError("Unknown registration mode")
    source_cloud = _preprocess(
        source, voxel_size, normal_neighbors, minimum_range, maximum_range
    )
    target_cloud = _preprocess(
        target, voxel_size, normal_neighbors, minimum_range, maximum_range
    )
    s = np.asarray(source_cloud.points)
    t = np.asarray(target_cloud.points)
    if min(len(s), len(t)) < 20:
        transformation = prior.copy()
        diagnostics = {
            "status": "prior_fallback",
            "accepted": False,
            "reason": "insufficient_processed_points",
            "iterations": 0,
        }
    else:
        normals = np.asarray(target_cloud.normals)
        valid = np.isfinite(normals).all(axis=1) & (
            np.linalg.norm(normals, axis=1) > 1e-8
        )
        if valid.sum() < 20:
            transformation = prior.copy()
            diagnostics = {
                "status": "prior_fallback",
                "accepted": False,
                "reason": "insufficient_valid_normals",
                "iterations": 0,
            }
        else:
            arguments = dict(
                sigma=residual_scale,
                iterations=max_iterations,
                distance=maximum_correspondence_distance,
            )
            if mode in {"map", "geometry", "orientation_balance"}:
                transformation, diagnostics = conventional(
                    s,
                    t[valid],
                    normals[valid],
                    prior,
                    covariance,
                    mode="grouped" if mode == "orientation_balance" else mode,
                    **arguments,
                )
            elif mode in {"proposed", "unadjusted"}:
                transformation, diagnostics = multiscale_solve(
                    s, t, normals, prior, covariance, voxel_size=voxel_size,
                    adjust=mode == "proposed", block_width=block_width,
                    normal_neighbors=normal_neighbors, **arguments)
            else:
                transformation, diagnostics = solve(
                    s,
                    t[valid],
                    normals[valid],
                    prior,
                    covariance,
                    adjust=mode != "robust_map",
                    robust_prior=mode != "gaussian_score",
                    block_width=block_width,
                    **arguments,
                )
            diagnostics["accepted"] = not diagnostics["status"].startswith("prior_fallback")
    aligned = source @ transformation[:3, :3].T + transformation[:3, 3]
    diagnostics.update(source_points=len(s), target_points=len(t))
    return RegistrationResult(
        transformation,
        aligned,
        diagnostics["status"],
        not diagnostics["accepted"],
        diagnostics,
    )
