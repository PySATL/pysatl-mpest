"""Checks of a mixture: sample points it does not cover and components of zero weight."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass

import numpy as np

from ..typings import UnivariateFloatArray, UnivariateIntArray
from .mixture import MixtureModel

# A zero weight is stored as about ``tiny``: ``MixtureModel`` adds ``tiny`` before taking the logarithm.
_ZERO_WEIGHT_LOG_THRESHOLD = np.log(2.0 * np.finfo(np.float64).tiny)


@dataclass(frozen=True, slots=True)
class SampleCoverage:
    """Sample points where the log-density of the mixture is not finite.

    Indices are in ascending order in both arrays, and the arrays do not intersect.

    Attributes
    ----------
    uncovered : UnivariateIntArray
        Indices of points where the log-density is ``-inf``: no component covers the point.
    undefined : UnivariateIntArray
        Indices of points where the log-density is ``NaN`` or ``+inf``: the density is undefined.
    """

    uncovered: UnivariateIntArray
    undefined: UnivariateIntArray


def sample_coverage(mixture: MixtureModel, X: UnivariateFloatArray) -> SampleCoverage:
    """Find the sample points where the log-density of the mixture is not finite.

    Parameters
    ----------
    mixture : MixtureModel
        Mixture whose log-density is checked at every point of ``X``.
    X : UnivariateFloatArray
        A one-dimensional sample; it is not checked for dimensionality or finiteness.

    Returns
    -------
    SampleCoverage
        Indices of the uncovered and undefined points; both arrays are empty when the
        log-density is finite at every point.
    """

    log_density = mixture.lpdf(X)

    uncovered = np.flatnonzero(log_density == -np.inf)
    undefined = np.flatnonzero(np.isnan(log_density) | np.isposinf(log_density))

    return SampleCoverage(uncovered=uncovered, undefined=undefined)


def zero_weight_components(mixture: MixtureModel) -> UnivariateIntArray:
    """Find the components of a mixture whose weight is zero.

    A weight of ``0.0`` given to :class:`~pysatl_mpest.core.mixture.MixtureModel` is stored as a tiny number,
    and it counts as zero here.

    Parameters
    ----------
    mixture : MixtureModel
        The mixture to check.

    Returns
    -------
    UnivariateIntArray
        Indices of the zero-weight components in ascending order.
    """

    return np.flatnonzero(mixture.log_weights <= _ZERO_WEIGHT_LOG_THRESHOLD)
