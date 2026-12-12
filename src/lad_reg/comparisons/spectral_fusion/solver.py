"""Robust scale-normalized point-to-plane geometry used by LAD-Reg."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import point_plane_jacobian, transform


def skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def se3_exp(tangent):
    """Map a rotation-then-translation tangent vector to SE(3)."""
    omega, velocity = tangent[:3], tangent[3:]
    angle = np.linalg.norm(omega)
    omega_hat = skew(omega)
    if angle < 1e-6:
        left_jacobian = np.eye(3) + omega_hat / 2.0 + omega_hat @ omega_hat / 6.0
    else:
        left_jacobian = (
            np.eye(3)
            + (1.0 - np.cos(angle)) / angle**2 * omega_hat
            + (angle - np.sin(angle)) / angle**3 * (omega_hat @ omega_hat)
        )
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(omega).as_matrix()
    result[:3, 3] = left_jacobian @ velocity
    return result


def solve_geometry(source, target, normals, initial, config):
    """Estimate the geometric source-to-target transformation.

    The normalized Hessian controls conditioning, while the optimization term
    retains an effective count of independent spatial-normal blocks.
    """
    center = np.mean(target, axis=0)
    scale = max(float(np.median(np.linalg.norm(target - center, axis=1))), 1e-3)
    recenter = np.eye(4)
    recenter[:3, 3] = center
    recenter_inv = np.linalg.inv(recenter)

    estimate = recenter_inv @ initial @ recenter
    centered_source = source - center
    centered_target = target - center
    tree = cKDTree(centered_target)
    sigma = float(config["geometric_sigma_m"])

    def linearize(transformation):
        transformed = transform(centered_source, transformation)
        distance, index = tree.query(transformed)
        keep = distance < config["max_corr_distance"]
        if keep.sum() < 20:
            raise ValueError("Too few correspondences")

        source_match = transformed[keep]
        target_match = centered_target[index[keep]]
        match_normals = normals[index[keep]]
        residual = np.sum((source_match - target_match) * match_normals, axis=1)
        weights = np.minimum(1.0, 0.1 / np.maximum(np.abs(residual), 1e-12))
        jacobian = point_plane_jacobian(source_match, match_normals)
        jacobian[:, :3] /= scale
        normalized_hessian = jacobian.T @ (weights[:, None] * jacobian) / weights.sum()
        return (
            normalized_hessian,
            jacobian,
            residual,
            weights,
            centered_source[keep],
            target_match,
            match_normals,
        )

    accepted_steps = 0
    for _ in range(int(config["max_iterations"])):
        (
            hessian,
            jacobian,
            residual,
            weights,
            source_match,
            target_match,
            match_normals,
        ) = linearize(estimate)
        weighted = weights / (weights.sum() * sigma**2)
        system = hessian / sigma**2
        gradient = jacobian.T @ (weighted * residual)
        step = np.linalg.solve(system + np.eye(6) * 1e-8, -gradient)
        step *= min(1.0, 0.5 / max(np.linalg.norm(step), 1e-12))
        old_objective = float(np.sum(weighted * residual * residual))

        updated = False
        accepted_fraction = 0.0
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            normalized_step = step * fraction
            normalized_step[:3] /= scale
            candidate = se3_exp(normalized_step) @ estimate
            candidate_points = transform(source_match, candidate)
            candidate_residual = np.sum(
                (candidate_points - target_match) * match_normals, axis=1
            )
            objective = float(
                np.sum(weighted * candidate_residual * candidate_residual)
            )
            if objective <= old_objective + 1e-12:
                estimate = candidate
                accepted_steps += 1
                accepted_fraction = fraction
                updated = True
                break
        if not updated or np.linalg.norm(step * accepted_fraction) < 1e-5:
            break

    hessian, *_ = linearize(estimate)
    eigenvalues = np.linalg.eigvalsh(hessian)
    diagnostics = {
        "geometric_lambda_min": float(eigenvalues[0]),
        "geometric_condition": float(eigenvalues[-1] / max(eigenvalues[0], 1e-12)),
        "geometric_iterations": accepted_steps,
        "scene_scale_m": scale,
    }
    return recenter @ estimate @ recenter_inv, diagnostics
