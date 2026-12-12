"""Public result type, validation, and motion-prediction covariance profiles."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegistrationResult:
    """Output of one source-to-target relative-pose update."""

    transformation: np.ndarray
    aligned_source: np.ndarray
    diagnostics: dict


def _mode_covariance(spec):
    rotation = np.deg2rad(np.asarray(spec["prior_rotation_std_deg"], dtype=float))
    translation = np.asarray(spec["prior_translation_std_m"], dtype=float)
    if rotation.shape != (3,) or translation.shape != (3,):
        raise ValueError("Mode standard deviations must each contain three values")
    return np.diag(np.r_[rotation * rotation, translation * translation])


def select_prior_covariance(mode, config):
    """Return the prediction covariance and its locomotion-mode policy."""
    modes = config["modes"]
    wheel = _mode_covariance(modes["wheel"])
    biped = _mode_covariance(modes["biped"])
    if mode == "wheel":
        return wheel, "wheel_specific"
    if mode == "biped":
        return biped, "biped_specific"
    if mode == "unknown":
        return (wheel + biped) / 2.0, "shared_conservative"
    raise ValueError(f"Unknown locomotion mode: {mode}")


def validate_points(name, value):
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite N x 3 array")
    if len(value) < 20:
        raise ValueError(f"{name} must contain at least 20 points")
    return value


def validate_transform(name, value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite 4 x 4 matrix")
    if not np.allclose(value[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} must be a homogeneous transformation")
    return value


def validate_covariance(name, value):
    """Return a finite, symmetric, positive-semidefinite 6 x 6 covariance."""
    value = np.asarray(value, dtype=float)
    if value.shape != (6, 6) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite 6 x 6 matrix")
    value = 0.5 * (value + value.T)
    if np.linalg.eigvalsh(value)[0] < -1e-12:
        raise ValueError(f"{name} must be positive semidefinite")
    return value
