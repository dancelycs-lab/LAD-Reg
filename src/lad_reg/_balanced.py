"""Anchored joint optimization with distinct-target support balancing."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def prior_residual(pose, prior, anchor):
    rotation = Rotation.from_matrix(pose[:3, :3] @ prior[:3, :3].T).as_rotvec()
    displacement = (
        pose[:3, :3] @ anchor + pose[:3, 3] - (prior[:3, :3] @ anchor + prior[:3, 3])
    )
    return np.r_[rotation, displacement]


def update(pose, increment, anchor):
    result = pose.copy()
    mapped_anchor = pose[:3, :3] @ anchor + pose[:3, 3]
    result[:3, :3] = Rotation.from_rotvec(increment[:3]).as_matrix() @ pose[:3, :3]
    result[:3, 3] = mapped_anchor + increment[3:] - result[:3, :3] @ anchor
    return result


def orientation_groups(normals, angle_degrees=10.0):
    """Partition target normals with sign-invariant spectral seeds."""
    if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) < 1e-8):
        raise ValueError("Target normals must be finite and nonzero")
    labels = np.full(len(normals), -1, dtype=int)
    remaining = np.arange(len(normals))
    threshold = np.cos(np.deg2rad(angle_degrees))
    group = 0
    while len(remaining):
        subset = normals[remaining]
        _, vectors = np.linalg.eigh(subset.T @ subset)
        seed = subset[np.argmax(np.abs(subset @ vectors[:, -1]))]
        selected = np.abs(subset @ seed) >= threshold
        if not selected.any():
            raise ValueError("Normal grouping requires unit-length normals")
        labels[remaining[selected]] = group
        remaining = remaining[~selected]
        group += 1
    return labels


def solve(
    source,
    target,
    normals,
    prior,
    covariance,
    *,
    mode="grouped",
    sigma=0.03,
    iterations=30,
    distance=1.0,
    angle_degrees=10.0,
    support_constant=20.0
):
    """Solve on preprocessed point arrays; covariance uses target-origin left tangents."""
    anchor = source.mean(axis=0)
    pose = prior.copy()
    tree = cKDTree(target)
    groups = (
        orientation_groups(normals, angle_degrees)
        if mode in {"grouped", "uniform"}
        else None
    )
    transport = np.eye(6)
    transport[3:, :3] = -skew(prior[:3, :3] @ anchor + prior[:3, 3])
    anchored_covariance = transport @ covariance @ transport.T
    precision = (
        np.linalg.inv(anchored_covariance + np.eye(6) * 1e-12)
        if mode != "geometry"
        else np.zeros((6, 6))
    )
    iteration_count = 0
    for iteration_count in range(1, iterations + 1):
        transformed = source @ pose[:3, :3].T + pose[:3, 3]
        distances, indices = tree.query(transformed)
        keep = distances < distance
        if keep.sum() < 20:
            return prior.copy(), {
                "status": "prior_fallback",
                "accepted": False,
                "correspondences": int(keep.sum()),
                "iterations": iteration_count,
            }
        transformed = transformed[keep]
        matched = target[indices[keep]]
        matched_normals = normals[indices[keep]]
        residual = np.einsum("ij,ij->i", matched_normals, transformed - matched)
        center = pose[:3, :3] @ anchor + pose[:3, 3]
        jacobian = np.c_[
            np.cross(transformed - center, matched_normals), matched_normals
        ]
        weights = (
            np.minimum(1.0, 1.345 * sigma / np.maximum(abs(residual), 1e-12)) / sigma**2
        )
        if mode in {"grouped", "uniform"}:
            labels = groups[indices[keep]]
            counts = np.bincount(labels)
            unique_targets = np.unique(indices[keep])
            supports = np.bincount(groups[unique_targets], minlength=len(counts))
            reliability = supports / (supports + support_constant)
            weights *= (
                reliability[labels] / counts[labels]
                if mode == "grouped"
                else reliability.sum() / len(labels)
            )
        motion_residual = prior_residual(pose, prior, anchor)
        motion_jacobian = np.zeros((6, 6))
        for axis in range(6):
            perturbation = np.zeros(6)
            perturbation[axis] = 1e-6
            motion_jacobian[:, axis] = (
                prior_residual(update(pose, perturbation, anchor), prior, anchor)
                - motion_residual
            ) / 1e-6
        information = (
            jacobian.T @ (weights[:, None] * jacobian)
            + motion_jacobian.T @ precision @ motion_jacobian
        )
        gradient = (
            jacobian.T @ (weights * residual)
            + motion_jacobian.T @ precision @ motion_residual
        )
        increment = np.linalg.solve(information + np.eye(6) * 1e-8, -gradient)
        increment *= min(1.0, 0.3 / max(np.linalg.norm(increment), 1e-12))
        previous_cost = float(
            np.sum(weights * residual * residual)
            + motion_residual @ precision @ motion_residual
        )
        accepted = False
        fixed_source = source[keep]
        for fraction in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            candidate = update(pose, fraction * increment, anchor)
            candidate_residual = np.einsum(
                "ij,ij->i",
                matched_normals,
                fixed_source @ candidate[:3, :3].T + candidate[:3, 3] - matched,
            )
            candidate_motion = prior_residual(candidate, prior, anchor)
            cost = float(
                np.sum(weights * candidate_residual * candidate_residual)
                + candidate_motion @ precision @ candidate_motion
            )
            if cost <= previous_cost + 1e-12:
                pose = candidate
                accepted = True
                break
        if not accepted or np.linalg.norm(fraction * increment) < 1e-6:
            break
    return pose, {
        "status": "ok",
        "accepted": True,
        "correspondences": int(keep.sum()),
        "iterations": iteration_count,
        "information_eigenvalues": np.linalg.eigvalsh(information).tolist(),
    }
