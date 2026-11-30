"""Provides the registry of implementations selected by the family and parametrization of an argument.

The registry is shared by the M-step strategies of ``estimators`` and the component estimators of
``initializers``, so it lives in ``core``, their common dependency. `functools.singledispatch` does
not fit: all components are of one class
:class:`~pysatl_core.families.ParametricFamilyDistribution`, so the class does not tell the family.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Mapping
from types import MappingProxyType

from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution
from pysatl_core.types import FamilyName

from . import _components

type DispatchKey = tuple[str, str]


class FamilyDispatch[Argument, Implementation]:
    """A registry of implementations keyed by ``(family name, parametrization name)``.

    :meth:`dispatch` builds the key of its argument with the ``key`` function and returns the
    implementation registered for that key.

    ``Argument`` is the type of the argument of :meth:`dispatch`: a component for the M-step
    strategies, a family for the component estimators, which have no component yet.
    ``Implementation`` is the type of the stored implementations: M-step strategies or estimation
    formulas of a component estimator.

    Parameters
    ----------
    key : Callable[[Argument], DispatchKey]
        Builds the key of an argument: :func:`component_dispatch_key` or :func:`family_dispatch_key`.
    default : Implementation | None
        Returned by :meth:`dispatch` when nothing is registered for the key. Without it an
        unregistered key raises :class:`NotImplementedError`.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        register
        supports
        dispatch
    """

    def __init__(self, key: Callable[[Argument], DispatchKey], default: Implementation | None = None) -> None:
        self._key = key
        self._default = default
        self._registry: dict[DispatchKey, Implementation] = {}

    @property
    def registry(self) -> Mapping[DispatchKey, Implementation]:
        """Mapping[DispatchKey, Implementation]: Registered implementations by key, read-only."""

        return MappingProxyType(self._registry)

    def register(self, family: FamilyName | str, parametrization: str) -> Callable[[Implementation], Implementation]:
        """Register an implementation for a family and parametrization.

        Called as ``formulas.register(FamilyName.NORMAL, "meanStd")(implementation)``, not as a
        decorator: ``mutmut`` does not mutate decorated functions.

        Parameters
        ----------
        family : FamilyName | str
            The family name.
        parametrization : str
            The parametrization name.

        Returns
        -------
        Callable[[Implementation], Implementation]
            Registers the implementation and returns it unchanged. Raises :class:`ValueError` if the
            pair is already registered; the earlier implementation is kept.
        """

        key = (str(family), parametrization)

        def add(implementation: Implementation) -> Implementation:
            if key in self._registry:
                raise ValueError(
                    f"An implementation is already registered for family '{key[0]}' and parametrization '{key[1]}'."
                )
            self._registry[key] = implementation
            return implementation

        return add

    def supports(self, argument: Argument) -> bool:
        """Check whether an implementation is registered for the key of the argument.

        The default implementation does not count.

        Parameters
        ----------
        argument : Argument
            The argument to check.

        Returns
        -------
        bool
            Whether an implementation is registered for the key.
        """

        return self._key(argument) in self._registry

    def dispatch(self, argument: Argument) -> Implementation:
        """Select the implementation for the key of the argument.

        Parameters
        ----------
        argument : Argument
            The argument to select the implementation for.

        Returns
        -------
        Implementation
            The implementation registered for the key, or the default one.

        Raises
        ------
        NotImplementedError
            If no implementation is registered for the pair and there is no default one.
        """

        name, parametrization = self._key(argument)
        implementation = self._registry.get((name, parametrization), self._default)
        if implementation is None:
            raise NotImplementedError(
                f"No implementation is registered for family '{name}' and parametrization '{parametrization}'."
            )
        return implementation


def component_dispatch_key(component: ParametricFamilyDistribution) -> DispatchKey:
    """Build the dispatch key of a component.

    The parametrization is the component's own: a ``Normal`` component created in ``meanVar`` gets
    ``("Normal", "meanVar")``.

    Parameters
    ----------
    component : ParametricFamilyDistribution
        The component to build the key for.

    Returns
    -------
    DispatchKey
        The pair ``(family name, parametrization name)`` of the component.
    """

    return component.family_name, component.parametrization_name


def family_dispatch_key(family: ParametricFamily) -> DispatchKey:
    """Build the dispatch key of a family.

    For ``family.view(...)`` the parametrization is the one of the view; fixed parameters do not
    affect the key.

    Parameters
    ----------
    family : ParametricFamily
        The family to build the key for.

    Returns
    -------
    DispatchKey
        The pair ``(family name, parametrization name)``.
    """

    name, parametrization, _ = _components.family_key(family)
    return name, parametrization
