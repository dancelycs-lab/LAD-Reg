"""Spectral fusion baseline for the indoor comparison."""

from .core import RegistrationResult
from .fusion import align_pair

__version__ = "1.0.0"


def align(
    source,
    target,
    initial,
    prediction,
    mode,
    config,
    prediction_covariance=None,
):
    """Run spectral fusion and return a :class:`RegistrationResult`."""
    return align_pair(
        source,
        target,
        initial,
        prediction,
        mode,
        config,
        prediction_covariance=prediction_covariance,
    )


__all__ = ["RegistrationResult", "align", "align_pair", "__version__"]
