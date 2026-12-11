"""Closed-form maximum likelihood estimation of a component from a cluster."""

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
    """Return the smallest and the largest values of the cluster."""

    free = {}
    if "lower_bound" not in fixed:
        free["lower_bound"] = float(X[h > 0].min())
    if "upper_bound" not in fixed:
        free["upper_bound"] = float(X[h > 0].max())
    return free


# Called instead of used as a decorator: mutmut does not mutate decorated functions.
_formulas.register(FamilyName.NORMAL, "meanStd")(_normal_mean_std)
_formulas.register(FamilyName.EXPONENTIAL, "rate")(_exponential_rate)
_formulas.register(FamilyName.CONTINUOUS_UNIFORM, "standard")(_continuous_uniform_standard)


class MLEComponentEstimator(ComponentEstimator):
    """Estimate the free parameters of a component by closed-form maximum likelihood formulas.

    The estimator supports ``Normal`` in the ``meanStd`` parametrization, ``Exponential`` in the ``rate``
    parametrization and ``ContinuousUniform`` in the ``standard`` parametrization. No optimization is performed.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        supports
        estimate
    """

    def supports(self, family: ParametricFamily) -> bool:
        """Return whether a closed-form formula is registered for the family and its parametrization.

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
        """Return the free parameters of a component of the family by its closed-form formula.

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
