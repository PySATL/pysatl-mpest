"""
Checks of a mixture: which sample points it does not cover and which components have zero weight.

The functions here only report what they find; the caller chooses the exception and its message.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass

import numpy as np

from ..typings import UnivariateFloatArray, UnivariateIntArray
from .mixture import MixtureModel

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

    A point is *uncovered* when the log-density of the mixture there is ``-inf``, and *undefined*
    when it is ``NaN`` or ``+inf`` — for example when a component has a ``NaN`` parameter or its
    density has a pole at the point. The criterion is the log-density of the mixture with its
    weights, so a component whose log-weight is ``-inf`` covers nothing.

    Parameters
    ----------
    mixture : MixtureModel
        Mixture whose weighted log-density is checked at every point of ``X``.
    X : UnivariateFloatArray
        A one-dimensional sample; its dimensionality and finiteness are the caller's
        responsibility and are not checked here.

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

    A component has zero weight when its normalized log-weight is at most ``log(2 * tiny)``, where ``tiny`` is
    ``np.finfo(np.float64).tiny``. ``MixtureModel`` adds ``tiny`` to every constructor weight before taking the
    logarithm, then normalizes the weights, whose sum may differ from one within ``np.isclose``. A weight of
    ``0.0`` is therefore stored as a number of the order of ``tiny``, not as exactly zero. The threshold
    ``log(2 * tiny)`` covers such stored weights with a margin. A component whose log-weight is ``-inf`` is
    zero-weight as well.

    The mixture is not changed, and no exception is raised.

    Parameters
    ----------
    mixture : MixtureModel
        Mixture whose normalized log-weights are checked.

    Returns
    -------
    UnivariateIntArray
        Indices of the zero-weight components in ascending order; empty when every component has positive
        weight above the threshold.
    """

    return np.flatnonzero(mixture.log_weights <= _ZERO_WEIGHT_LOG_THRESHOLD)
