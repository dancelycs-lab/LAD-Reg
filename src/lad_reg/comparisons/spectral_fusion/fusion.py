"""Plane-level complementary translation and rotation fusion."""

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from .baselines import preprocess
from .core import (
    RegistrationResult,
    select_prior_covariance,
    validate_covariance,
    validate_points,
    validate_transform,
)
from .geometry import transform
from .solver import solve_geometry


def plane_observability(target_cloud, config):
    """Extract dominant planes and return the complementary translation gate."""
    spec = config["plane_consensus"]
    points = np.asarray(target_cloud.points)
    remaining = np.arange(len(points))
    minimum = max(
        int(spec["min_points"]),
        int(np.ceil(float(spec["min_support_fraction"]) * len(points))),
    )
    normals = []
    supports = []

    for plane_index in range(int(spec["max_planes"])):
        if len(remaining) < minimum:
            break
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[remaining]))
        o3d.utility.random.seed(int(spec["ransac_seed"]) + plane_index)
        threshold = float(
            spec.get(
                "distance_threshold_m",
                spec["distance_threshold_voxel_fraction"] * config["voxel_size"],
            )
        )
        model, inliers = cloud.segment_plane(
            distance_threshold=threshold,
            ransac_n=3,
            num_iterations=int(spec["ransac_iterations"]),
        )
        if len(inliers) < minimum:
            break
        normal = np.asarray(model[:3], dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-12)
        normals.append(normal)
        supports.append(len(inliers))
        remaining = np.delete(remaining, np.asarray(inliers, dtype=int))

    coverage = float(sum(supports)) / max(len(points), 1)
    active = bool(normals) and coverage >= float(spec.get("min_total_coverage", 0.0))
    if not active:
        return np.zeros((3, 3)), np.zeros(3), normals, supports, coverage, False

    information = sum(
        (np.outer(normal, normal) for normal in normals), np.zeros((3, 3))
    ) / len(normals)
    values, vectors = np.linalg.eigh(information)
    ratios = np.maximum(values, 0.0) / max(values[-1], 1e-12)
    low = float(config["observability_low"])
    high = float(config["observability_high"])
    prior_weights = 1.0 - np.clip((ratios - low) / (high - low), 0.0, 1.0)
    gate = vectors @ np.diag(prior_weights) @ vectors.T
    return (gate + gate.T) / 2.0, ratios, normals, supports, coverage, True


def fuse_pose(geometry, prediction, target_cloud, config, prediction_covariance):
    """Fuse geometry and prediction in plane-derived complementary subspaces."""
    translation_gate, translation_ratios, normals, supports, coverage, active = (
        plane_observability(target_cloud, config)
    )
    estimate = np.asarray(geometry, dtype=float).copy()
    diagnostics = {
        "translation_observability_ratios": translation_ratios.tolist(),
        "translation_prior_gate_eigenvalues": np.linalg.eigvalsh(
            translation_gate
        ).tolist(),
        "dominant_plane_normals": [normal.tolist() for normal in normals],
        "dominant_plane_supports": supports,
        "dominant_plane_count": len(normals),
        "dominant_plane_coverage": coverage,
        "translation_gate_active": active,
        "weak_translation_directions": int(
            np.sum(np.linalg.eigvalsh(translation_gate) > 0.5)
        ),
    }
    if not active:
        diagnostics.update(
            {
                "rotation_observability_ratios": [],
                "rotation_geometry_gate_eigenvalues": [],
                "rotation_gate_active": False,
                "weak_rotation_directions": 0,
            }
        )
        return estimate, diagnostics

    estimate[:3, 3] = geometry[:3, 3] + translation_gate @ (
        prediction[:3, 3] - geometry[:3, 3]
    )

    covariance = np.asarray(prediction_covariance, dtype=float)
    rotation_rms_deg = float(np.rad2deg(np.sqrt(np.trace(covariance[:3, :3]))))
    rotation_trusted = rotation_rms_deg <= float(config["rotation_prior_trust_rms_deg"])
    diagnostics.update(
        {
            "rotation_prior_trusted": rotation_trusted,
            "rotation_prior_rms_deg": rotation_rms_deg,
        }
    )
    if not rotation_trusted:
        diagnostics.update(
            {
                "rotation_observability_ratios": [],
                "rotation_geometry_gate_eigenvalues": [],
                "rotation_gate_active": False,
                "weak_rotation_directions": 0,
            }
        )
        return estimate, diagnostics

    identity = np.eye(3)
    rotation_information = sum(
        (identity - np.outer(normal, normal) for normal in normals),
        np.zeros((3, 3)),
    ) / len(normals)
    values, vectors = np.linalg.eigh(rotation_information)
    ratios = np.maximum(values, 0.0) / max(values[-1], 1e-12)
    low = float(config["observability_low"])
    high = float(config["observability_high"])
    geometry_weights = np.clip((ratios - low) / (high - low), 0.0, 1.0)
    geometry_gate = vectors @ np.diag(geometry_weights) @ vectors.T

    correction = Rotation.from_matrix(
        geometry[:3, :3] @ prediction[:3, :3].T
    ).as_rotvec()
    estimate[:3, :3] = (
        Rotation.from_rotvec(geometry_gate @ correction).as_matrix()
        @ prediction[:3, :3]
    )
    diagnostics.update(
        {
            "rotation_observability_ratios": ratios.tolist(),
            "rotation_geometry_gate_eigenvalues": np.linalg.eigvalsh(
                geometry_gate
            ).tolist(),
            "rotation_gate_active": True,
            "weak_rotation_directions": int(np.sum(geometry_weights < 0.5)),
        }
    )
    return estimate, diagnostics


def align_pair(
    source, target, initial, prediction, mode, config, prediction_covariance=None
):
    """Estimate the LAD-Reg source-to-target transformation and aligned cloud."""
    source = validate_points("source", source)
    target = validate_points("target", target)
    initial = validate_transform("initial", initial)
    prediction = validate_transform("prediction", prediction)

    source_cloud = preprocess(source, config)
    target_cloud = preprocess(target, config)
    source_points = np.asarray(source_cloud.points)
    target_points = np.asarray(target_cloud.points)
    target_normals = np.asarray(target_cloud.normals)
    if prediction_covariance is None:
        covariance, policy = select_prior_covariance(mode, config)
    else:
        covariance = validate_covariance("prediction_covariance", prediction_covariance)
        policy = "supplied_covariance"

    geometry, geometry_diagnostics = solve_geometry(
        source_points, target_points, target_normals, initial, config
    )
    estimate, fusion_diagnostics = fuse_pose(
        geometry, prediction, target_cloud, config, covariance
    )
    diagnostics = {
        **geometry_diagnostics,
        **fusion_diagnostics,
        "mode": mode,
        "prediction_covariance_policy": policy,
        "source_points_used": len(source_points),
        "target_points_used": len(target_points),
    }
    return RegistrationResult(
        transformation=estimate,
        aligned_source=transform(source, estimate),
        diagnostics=diagnostics,
    )
