"""Method-of-moments estimation of a component from a cluster."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Mapping

import numpy as np
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName

from ....core import _components
from ....core._dispatch import FamilyDispatch, family_dispatch_key
from ....typings import UnivariateFloatArray
from .base import ComponentEstimator

type Formula = Callable[[UnivariateFloatArray, UnivariateFloatArray, Mapping[str, float]], dict[str, float]]

_formulas: FamilyDispatch[ParametricFamily, Formula] = FamilyDispatch(family_dispatch_key)


def _normal_mean_std(X: UnivariateFloatArray, h: UnivariateFloatArray, fixed: Mapping[str, float]) -> dict[str, float]:
    """Return the weighted mean and the standard deviation, around the fixed ``mu`` when it is fixed."""

    free = {}
    if "mu" not in fixed:
        free["mu"] = float(np.average(X, weights=h))
    if "sigma" not in fixed:
        m = fixed["mu"] if "mu" in fixed else free["mu"]
        free["sigma"] = float(np.sqrt(np.average((X - m) ** 2, weights=h)))
    return free


def _exponential_rate(X: UnivariateFloatArray, h: UnivariateFloatArray, fixed: Mapping[str, float]) -> dict[str, float]:
    """Return the inverse of the weighted mean."""

    return {"lambda_": float(1.0 / np.average(X, weights=h))}


def _continuous_uniform_standard(
    X: UnivariateFloatArray, h: UnivariateFloatArray, fixed: Mapping[str, float]
) -> dict[str, float]:
    """Return the interval centered at the weighted mean, with the half-width from the weighted deviation."""

    mean = float(np.average(X, weights=h))
    half_width = float(np.sqrt(3.0)) * float(np.sqrt(np.average((X - mean) ** 2, weights=h)))
    free = {}
    if "lower_bound" not in fixed:
        lower = 2.0 * mean - fixed["upper_bound"] if "upper_bound" in fixed else mean - half_width
        free["lower_bound"] = float(lower)
    if "upper_bound" not in fixed:
        upper = 2.0 * mean - fixed["lower_bound"] if "lower_bound" in fixed else mean + half_width
        free["upper_bound"] = float(upper)
    return free


# Called instead of used as a decorator: mutmut does not mutate decorated functions.
_formulas.register(FamilyName.NORMAL, "meanStd")(_normal_mean_std)
_formulas.register(FamilyName.EXPONENTIAL, "rate")(_exponential_rate)
_formulas.register(FamilyName.CONTINUOUS_UNIFORM, "standard")(_continuous_uniform_standard)


class MomentsComponentEstimator(ComponentEstimator):
    """Estimate the free parameters of a component by the method of moments.

    The estimator supports ``Normal`` in the ``meanStd`` parametrization, ``Exponential`` in the ``rate``
    parametrization and ``ContinuousUniform`` in the ``standard`` parametrization. For ``Normal`` and ``Exponential``
    the result coincides with :class:`~.MLEComponentEstimator`. For ``ContinuousUniform`` the interval may not cover
    the whole cluster, and then the pair does not cover it.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        supports
        estimate

    Examples
    --------
    Pass the estimator to :class:`~pysatl_mpest.initializers.ClusterInitializer` explicitly:

    .. code-block:: python

        ClusterInitializer(partitioner, component_estimator=MomentsComponentEstimator())
    """

    def supports(self, family: ParametricFamily) -> bool:
        """Return whether a method-of-moments formula is registered for the family and its parametrization.

        Parameters fixed via ``family.view(...)`` do not affect the answer.

        Parameters
        ----------
        family : ParametricFamily

        Returns
        -------
        bool
            Whether :meth:`estimate` accepts the family.
        """

        return _formulas.supports(family)

    def estimate(self, X: UnivariateFloatArray, h: UnivariateFloatArray, family: ParametricFamily) -> dict[str, float]:
        """Return the free parameters of a component of the family by its method-of-moments formula.

        The estimator does not raise :class:`~.ComponentEstimationError` and does not check the data: the calling
        code checks the cluster and the result.

        Parameters
        ----------
        X : UnivariateFloatArray
            The whole sample.
        h : UnivariateFloatArray
            Column of the partition matrix as ``float64``: 1.0 for the points of the cluster and 0.0 for
            the others.
        family : ParametricFamily

        Returns
        -------
        dict[str, float]
            Values of the free parameters of the family only.

        Raises
        ------
        NotImplementedError
            If no formula is registered for the family and parametrization.
        """

        return _formulas.dispatch(family)(X, h, _components.family_fixed_parameters(family))
