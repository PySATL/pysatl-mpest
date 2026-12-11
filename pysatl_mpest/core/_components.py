"""
Internal helpers for working with mixture components, which are `pysatl-core` distributions, and
with the `pysatl-core` parametric families those components are created from.

All access to `pysatl-core` distribution and family internals is kept in this module so that a change
of the `pysatl-core` API affects a single place.

A component created from ``family.view(...)`` stores only its free parameters; the fixed ones live in the
view. `pysatl-core` has no public way to get from such a component to its view
(``component.family`` returns the base family from the registry), so ``_family`` reads it from the
parametrization class. Supports of families whose support does not depend on parameters are kept in a table
of predicates in this module, see :func:`in_fixed_support`.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution
from pysatl_core.families.parametric_family import PartialParametricFamily
from pysatl_core.types import CharacteristicName, FamilyName

from ..typings import BoolArray, FloatArray, UnivariateFloatArray

type ComponentKey = tuple[str, str, tuple[tuple[str, float], ...]]
type FamilyKey = tuple[str, str, tuple[tuple[str, float], ...]]

_FIXED_SUPPORTS: dict[str, Callable[[UnivariateFloatArray], BoolArray]] = {
    FamilyName.EXPONENTIAL: lambda X: X >= 0,
}


def lpdf(component: ParametricFamilyDistribution, X: ArrayLike) -> np.float64 | FloatArray:
    """Log-density of a component; points outside support evaluate to -inf."""

    return _evaluate(component, CharacteristicName.LPDF, X)


def pdf(component: ParametricFamilyDistribution, X: ArrayLike) -> np.float64 | FloatArray:
    """Probability density of a component."""

    return _evaluate(component, CharacteristicName.PDF, X)


def ppf(component: ParametricFamilyDistribution, q: ArrayLike) -> np.float64 | FloatArray:
    """Quantile function of a component; the probabilities are not checked here."""

    return _evaluate(component, CharacteristicName.PPF, q)


def interquartile_width(component: ParametricFamilyDistribution) -> float:
    """Interquartile width ``ppf(0.75) - ppf(0.25)`` of a component.

    Parameters
    ----------
    component : ParametricFamilyDistribution
        The component.

    Returns
    -------
    float
        The difference of the upper and the lower quartile, as computed; ``NaN`` is not replaced.
    """

    lower, upper = np.asarray(ppf(component, (0.25, 0.75)))
    return float(upper - lower)


def free_parameters(component: ParametricFamilyDistribution) -> dict[str, float]:
    """Free (optimizable) parameters of a component in its current parametrization."""

    return dict(component.parameters)


def fixed_parameters(component: ParametricFamilyDistribution) -> dict[str, float]:
    """Parameters fixed via family view, or empty if created without a view."""

    return family_fixed_parameters(_family(component))


def all_parameters(component: ParametricFamilyDistribution) -> dict[str, float]:
    """Combined fixed and free parameters of a component."""

    return {**fixed_parameters(component), **free_parameters(component)}


def with_parameters(component: ParametricFamilyDistribution, **updates: float) -> ParametricFamilyDistribution:
    """Rebuild component with updated free parameter values, leaving the original unchanged.

    The new component gets the default sampling and computation strategies, so custom ones of the original
    are not carried over.

    Raises
    ------
    ValueError
        If a name in ``updates`` is not a free parameter of the component, or if the new values violate the
        constraints of the parametrization. The M-step strategies treat the latter as an infeasible point.
    """

    free = free_parameters(component)
    if unknown := set(updates) - set(free):
        raise ValueError(f"Cannot update {sorted(unknown)}: the free parameters of the component are {sorted(free)}.")

    return _family(component).distribution(
        parametrization_name=component.parametrization_name,
        sampling_strategy=None,
        computation_strategy=None,
        **{**free, **updates},
    )


def component_key(component: ParametricFamilyDistribution) -> ComponentKey:
    """Hashable key (family, parametrization, sorted parameter pairs) for equality and hashing."""

    return (
        component.family_name,
        component.parametrization_name,
        tuple(sorted(all_parameters(component).items())),
    )


def family_fixed_parameters(family: ParametricFamily) -> dict[str, float]:
    """Parameters fixed via ``family.view(...)``, or empty for a family that is not a view.

    The values are returned as passed to ``view`` and the result is a new dictionary, so changing it
    does not affect the family.
    """

    if isinstance(family, PartialParametricFamily):
        return dict(family.fixed_parameters)
    return {}


def family_free_parameter_names(family: ParametricFamily) -> tuple[str, ...]:
    """Names of the parameters that ``family.distribution(...)`` expects, in declaration order.

    For a plain family these are all parameters of the base parametrization; for a view, the
    unfixed parameters of its parametrization. The order is the same as in :func:`free_parameters`
    of a component of this family.
    """

    return tuple(getattr(family.base, "__dataclass_fields__"))


def family_key(family: ParametricFamily) -> FamilyKey:
    """Hashable key (family name, parametrization, sorted fixed parameter pairs) distinguishing families.

    The parametrization is the one ``family.distribution(...)`` uses by default: the base one for a
    plain family, the chosen one for a view. A view without fixed parameters in the base
    parametrization has the same key as the plain family.
    """

    return (
        family.name,
        family.base_parametrization_name,
        tuple(sorted(family_fixed_parameters(family).items())),
    )


def component_family_key(component: ParametricFamilyDistribution) -> FamilyKey:
    """Family key of a component, in the form of :func:`family_key`.

    The parametrization is taken from the component itself, so a component of a plain family in a
    non-base parametrization gets the key of a view in that parametrization. Unlike
    :func:`component_key`, it does not depend on the values of the free parameters.
    """

    return (
        component.family_name,
        component.parametrization_name,
        tuple(sorted(fixed_parameters(component).items())),
    )


def in_fixed_support(family: ParametricFamily, X: UnivariateFloatArray) -> BoolArray:
    """Mask of the points that lie in the support of a family whose support does not depend on parameters.

    The support is fixed when it is the same for every value of the parameters of the family. For
    ``Exponential`` it is ``x >= 0`` for any ``lambda_``. For ``ContinuousUniform`` the support depends
    on the bounds, so there is no entry for it. A family without an entry has no such filter, and every
    point is marked ``True``. The entries are predicates, not bounds, so that an open boundary can be
    given: the support of ``Lognormal`` or ``Weibull`` is ``x > 0``.

    Parameters
    ----------
    family : ParametricFamily
        The family. A view is looked up by its family name, so it gets the entry of its base family.
    X : UnivariateFloatArray
        The points to check. The array is not changed.

    Returns
    -------
    BoolArray
        A new boolean array of the shape of ``X``; ``True`` marks the points inside the fixed support.
    """

    predicate = _FIXED_SUPPORTS.get(family.name)
    if predicate is None:
        return np.ones(X.shape, dtype=np.bool_)
    return np.asarray(predicate(X), dtype=np.bool_)


def _evaluate(
    component: ParametricFamilyDistribution, characteristic: CharacteristicName, X: ArrayLike
) -> np.float64 | FloatArray:
    result = np.asarray(
        component.calculate_characteristic(characteristic, np.asarray(X, dtype=np.float64)), dtype=np.float64
    )
    return result[()] if result.ndim == 0 else result


def _family(component: ParametricFamilyDistribution) -> ParametricFamily:
    """For a component created from ``view`` this is the view itself, otherwise the base family."""

    return type(component.parametrization).__family__
