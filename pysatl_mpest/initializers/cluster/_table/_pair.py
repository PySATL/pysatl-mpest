"""Evaluation of a pair of a family and a cluster, with the checks of the estimator's answer."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass
from typing import Any

import numpy as np
from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution

from ....core import _components
from ....typings import UnivariateFloatArray
from ...exceptions import ComponentEstimationError
from ..component_estimators.base import ComponentEstimator
from . import _validation


@dataclass(frozen=True, slots=True)
class PairEvaluation:
    """Result of evaluating a pair of a family and a cluster.

    The pair is estimated (a component, a finite log-likelihood and no reason), does not cover its cluster (a
    component and a non-finite log-likelihood), or is not estimated (no component, log-likelihood ``-inf``).

    Attributes
    ----------
    component : ParametricFamilyDistribution or None
        Component, or ``None`` when the pair is not estimated.
    loglikelihood : float
        Log-likelihood of the points of the cluster under the component, not normalized; ``NaN`` and ``+inf``
        are kept as computed.
    reason : str or None
        Why the pair is not estimated or does not cover its cluster; ``None`` for an estimated pair.
    """

    component: ParametricFamilyDistribution | None
    loglikelihood: float
    reason: str | None


def evaluate_pair(
    X: UnivariateFloatArray,
    h: UnivariateFloatArray,
    family: ParametricFamily,
    component_estimator: ComponentEstimator,
    scale: float,
    min_relative_width: float,
    *,
    relaxed: bool = False,
) -> PairEvaluation:
    """Estimate the component of one family on one cluster and evaluate it.

    An estimator's :class:`~.ComponentEstimationError` makes the pair not estimated, with its message as the reason.
    Other exceptions of the estimator pass through.

    Parameters
    ----------
    X : UnivariateFloatArray
    h : UnivariateFloatArray
        Column of the partition matrix as ``float64``: 1.0 for the points of the cluster.
    family : ParametricFamily
    component_estimator : ComponentEstimator
    scale : float
        Standard deviation of the whole sample.
    min_relative_width : float
        Coefficient ``c`` of the minimal relative width: the interquartile width of the component must exceed
        ``c`` times ``scale``.
    relaxed : bool, optional
        If ``True``, the log-likelihood and the reason count only the points of the cluster inside the fixed support
        of the family; the estimate and the other checks are the same. This is the soft mode of the fallback of
        :class:`~pysatl_mpest.initializers.ClusterInitializer`.

    Returns
    -------
    PairEvaluation
        The state of the pair, see :class:`~.PairEvaluation`.

    Raises
    ------
    TypeError
        If the estimator returned keys other than the free parameters of the family, or a value that is not a
        real scalar.
    """

    # The checks, in order: enough distinct values before the estimator is called; keys of its answer; real scalar
    # type and finiteness of the values; constraints of the parametrization; width of the component; finiteness of
    # the log-likelihood of the cluster. Numpy warnings are suppressed: a numerical failure is a state of the pair.
    with np.errstate(all="ignore"):
        inside = _components.in_fixed_support(family, X)
        dropped = np.any((h > 0) & ~inside)
        h_inside = h * inside if dropped else h
        points = X[h_inside > 0] if relaxed else X[h > 0]

        names = _components.family_free_parameter_names(family)
        n_distinct = len(np.unique(X[h_inside > 0]))
        if not _validation.has_enough_distinct_values(n_distinct, len(names)):
            scope = " in the support of the family" if dropped else ""
            return PairEvaluation(
                None,
                -np.inf,
                f"the cluster has {n_distinct} distinct values{scope}, "
                f"fewer than the {len(names)} free parameters of the family.",
            )

        try:
            raw: dict[str, Any] = component_estimator.estimate(X, h_inside, family)
        except ComponentEstimationError as error:
            return PairEvaluation(None, -np.inf, str(error))

        if set(raw) != set(names):
            raise TypeError(
                f"The component estimator returned parameters {sorted(raw)}, "
                f"but the free parameters of the family are {sorted(names)}."
            )

        prepared = _build_component(raw, names, family)
        if isinstance(prepared, str):
            return PairEvaluation(None, -np.inf, prepared)

        _, component = prepared
        if failure := _width_failure(component, scale, min_relative_width):
            return PairEvaluation(None, -np.inf, failure)

        logdensities = _components.lpdf(component, points)
        loglikelihood = float(np.sum(logdensities))
        if np.isfinite(loglikelihood):
            return PairEvaluation(component, loglikelihood, None)

        outside = points[np.isneginf(logdensities)]
        if len(outside) > 0:
            examples = ", ".join(str(float(x)) for x in outside[:3])
            reason = (
                f"{len(outside)} of {len(points)} points of the cluster are outside the support "
                f"of the component, for example {examples}."
            )
        else:
            reason = f"the log-likelihood of the cluster is {loglikelihood}."

        return PairEvaluation(component, loglikelihood, reason)


def _build_component(
    raw: dict[str, Any],
    names: tuple[str, ...],
    family: ParametricFamily,
) -> tuple[dict[str, float], ParametricFamilyDistribution] | str:
    """Free parameters and the component built from the estimator answer, or the reason they cannot be built."""

    for name in names:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(
                f"The component estimator returned a value of type {type(value).__name__} "
                f"for parameter '{name}'; a real scalar is expected."
            )

    free: dict[str, float] = {name: float(raw[name]) for name in names}
    if not all(np.isfinite(value) for value in free.values()):
        return f"the estimated parameters are not finite: {free}."

    # `distribution` also takes optional keyword arguments of other types, so mypy accepts `**` only for `Any` values.
    parameters: dict[str, Any] = free
    try:
        component = family.distribution(**parameters)
    except ValueError as error:
        return f"the estimated parameters {free} violate the constraints of the parametrization: {error}"

    return free, component


def _width_failure(component: ParametricFamilyDistribution, scale: float, min_relative_width: float) -> str | None:
    """Failure message for a component whose interquartile width is too narrow relative to ``scale``, if any."""

    width = _components.interquartile_width(component)
    if _validation.component_is_wide_enough(width, scale, min_relative_width):
        return None

    return (
        f"the interquartile width of the component {width} does not exceed "
        f"{min_relative_width} of the sample standard deviation {scale}."
    )
