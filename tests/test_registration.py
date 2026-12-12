import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from lad_reg import align
from lad_reg._solver import solve, adjusted_information
from lad_reg._balanced import skew, orientation_groups


def plane():
    rng = np.random.default_rng(42)
    points = rng.uniform(-2, 2, (250, 3))
    points[:, 2] = 0
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    prior = np.eye(4)
    prior[:3, 3] = [0.15, -0.07, 0.12]
    covariance = np.diag([0.03**2] * 3 + [0.1**2] * 3)
    return points, normals, prior, covariance


def test_uniform_source_replication():
    p, n, prior, cov = plane()
    a, _ = solve(p, p, n, prior, cov)
    b, _ = solve(np.tile(p, (4, 1)), p, n, prior, cov)
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_translation_origin_covariance_transport():
    p, n, prior, cov = plane()
    a, _ = solve(p, p, n, prior, cov)
    s = np.eye(4)
    s[:3, :3] = np.eye(3)
    s[:3, 3] = [2.0, -1.0, 3.0]
    adj = np.zeros((6, 6))
    adj[:3, :3] = adj[3:, 3:] = s[:3, :3]
    adj[3:, :3] = skew(s[:3, 3]) @ s[:3, :3]
    q = p @ s[:3, :3].T + s[:3, 3]
    b, _ = solve(q, q, n @ s[:3, :3].T, s @ prior @ np.linalg.inv(s), adj @ cov @ adj.T)
    np.testing.assert_allclose(b, s @ a @ np.linalg.inv(s), atol=1e-6)


def test_unobserved_plane_translation_is_not_recovered():
    p, n, prior, cov = plane()
    a, _ = solve(p, p, n, prior, cov)
    np.testing.assert_allclose(a[:2, 3], prior[:2, 3], atol=1e-3)
    assert abs(a[2, 3]) < abs(prior[2, 3])


def test_insufficient_points_preserve_prior_and_status():
    p, _, prior, cov = plane()
    result = align(p[:3], p[:3], prior, cov)
    assert result.used_prior_fallback
    assert result.status == "prior_fallback"
    np.testing.assert_array_equal(result.transformation, prior)


def test_invalid_covariance_rejected():
    p, _, prior, cov = plane()
    cov[0, 0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        align(p, p, prior, cov)


def test_zero_normals_rejected():
    with pytest.raises(ValueError, match="nonzero"):
        orientation_groups(np.zeros((20, 3)))


def test_finite_precision_reference_rotation():
    p, _, prior, cov = plane()
    prior[0, 0] += 8e-6
    result = align(p[:3], p[:3], prior, cov)
    assert result.used_prior_fallback
    np.testing.assert_array_equal(result.transformation, prior)


def test_scaled_rotation_rejected():
    p, _, prior, cov = plane()
    prior[0, 0] = 1.01
    with pytest.raises(ValueError, match="SO"):
        align(p, p, prior, cov)


def test_information_adjustment_preserves_nullspace_and_bounds():
    rng = np.random.default_rng(81)
    jacobian = rng.normal(size=(80, 6))
    jacobian[:, 3:] = 0
    weights = rng.uniform(0.2, 2, 80)
    residual = rng.normal(size=80)
    labels = np.repeat(np.arange(8), 10)
    effective, gradient, correction, diagnostic = adjusted_information(
        jacobian, weights, residual, labels
    )
    raw = jacobian.T @ (weights[:, None] * jacobian)
    assert np.linalg.eigvalsh(effective).min() >= -1e-9
    assert np.linalg.eigvalsh(raw - effective).min() >= -1e-9
    np.testing.assert_allclose(effective[:, 3:], 0, atol=1e-10)
    np.testing.assert_allclose(gradient, -effective @ correction, atol=1e-10)


def test_dense_information_identity():
    rng = np.random.default_rng(82)
    jacobian = rng.normal(size=(80, 6))
    weights = rng.uniform(0.2, 2, 80)
    residual = rng.normal(size=80)
    labels = np.repeat(np.arange(8), 10)
    effective, _, correction, _ = adjusted_information(
        jacobian, weights, residual, labels
    )
    raw = jacobian.T @ (weights[:, None] * jacobian)
    scores = np.zeros((8, 6))
    np.add.at(
        scores,
        labels,
        jacobian * (weights * (residual + jacobian @ correction))[:, None],
    )
    dispersion = scores.T @ scores * 8 / 7
    np.testing.assert_allclose(
        effective, raw @ np.linalg.solve(raw + dispersion, raw), atol=1e-9
    )


def test_exact_alignment_cross_region_stop_is_not_a_prior_fallback():
    p, _, _, cov = plane()
    result = align(p, p, np.eye(4), cov, preset="indoor")
    assert result.status == "cross_region_stop"
    assert not result.used_prior_fallback
    assert result.diagnostics["accepted"]
    np.testing.assert_allclose(result.transformation, np.eye(4), atol=1e-12)


def test_no_overlap_multiscale_preserves_original_prior():
    p, _, prior, cov = plane()
    prior[:3, 3] = [100, 100, 100]
    result = align(p, p, prior, cov, preset="indoor")
    assert result.used_prior_fallback
    assert len(result.diagnostics["stages"]) == 3
    assert all(stage["status"] == "prior_fallback" for stage in result.diagnostics["stages"])
    np.testing.assert_array_equal(result.transformation, prior)
