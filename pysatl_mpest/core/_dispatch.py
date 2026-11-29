"""Provides the shared registry dispatched by the pair ``(family name, parametrization name)``.

The registry lives in ``core`` because it is needed both by the M-step strategies of ``estimators``
and by the component estimators of ``initializers``, and ``core`` is the common dependency of
the two packages.

`functools.singledispatch` cannot do this selection: all components are `pysatl-core` distributions
of one class :class:`~pysatl_core.families.ParametricFamilyDistribution`, and all families are
instances of :class:`~pysatl_core.families.ParametricFamily` or its view, so by the class of the
first argument a normal distribution cannot be told apart from an exponential one. The selection
goes by the pair of names instead.

The key is built by a key function passed to the registry: :func:`component_dispatch_key` takes it
from a ready component (the case of the M-step strategies, which act on components of a mixture),
and :func:`family_dispatch_key` takes it from the family itself (the case of the component
estimators, where a component does not exist yet and only the family is at hand).

The registry itself is not callable: being called is the job of the ``StrategyDispatch`` subclass
in ``estimators``, because the estimation formulas of the component estimators do not receive the
selection argument when invoked. Registrations are made by calling the function returned by
:meth:`FamilyDispatch.register` with the implementation instead of using it as a decorator,
because ``mutmut`` does not mutate decorated functions.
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


class FamilyDispatch[A, F]:
    """A registry of implementations keyed by ``(family name, parametrization name)``.

    The key of an argument of :meth:`supports` and :meth:`dispatch` is built by the key function
    the registry is constructed with. A family or a component created from ``family.view(...)``
    is dispatched by the parametrization of the view; fixed parameters do not affect the selection.

    Parameters
    ----------
    key : Callable[[A], DispatchKey]
        A function that builds the pair ``(family name, parametrization name)`` from the argument
        of :meth:`supports` and :meth:`dispatch`: :func:`component_dispatch_key` or
        :func:`family_dispatch_key`.
    default : F | None
        The implementation returned by :meth:`dispatch` when nothing is registered for the pair.
        ``None`` means there is no default and an unregistered pair raises
        :class:`NotImplementedError`.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        register
        supports
        dispatch
    """

    def __init__(self, key: Callable[[A], DispatchKey], default: F | None = None) -> None:
        self._key = key
        self._default = default
        self._registry: dict[DispatchKey, F] = {}

    @property
    def registry(self) -> Mapping[DispatchKey, F]:
        """Mapping[DispatchKey, F]: Registered implementations by ``(family name, parametrization name)``."""

        return MappingProxyType(self._registry)

    def register(self, family: FamilyName | str, parametrization: str) -> Callable[[F], F]:
        """Register an implementation for a family and parametrization.

        Called as ``formulas.register(FamilyName.NORMAL, "meanStd")(implementation)``.

        Parameters
        ----------
        family : FamilyName | str
            The name of the family the implementation is for.
        parametrization : str
            The name of the parametrization of the family the implementation is for.

        Returns
        -------
        Callable
            A function that registers the implementation it is called with and returns it unchanged.
            The returned function raises :class:`ValueError` if an implementation is already
            registered for the family and parametrization; the earlier registration is kept.
        """

        key = (str(family), parametrization)

        def add(implementation: F) -> F:
            if key in self._registry:
                raise ValueError(
                    f"An implementation is already registered for family '{key[0]}' and parametrization '{key[1]}'."
                )
            self._registry[key] = implementation
            return implementation

        return add

    def supports(self, argument: A) -> bool:
        """Check whether an implementation is registered for the argument's pair of names.

        The default implementation is not taken into account.

        Parameters
        ----------
        argument : A
            The argument to check.

        Returns
        -------
        bool
            Whether :meth:`dispatch` would find a registered implementation for the argument.
        """

        return self._key(argument) in self._registry

    def dispatch(self, argument: A) -> F:
        """Select the implementation for the argument's pair of names.

        Parameters
        ----------
        argument : A
            The argument to select the implementation for.

        Returns
        -------
        F
            The implementation registered for the family and parametrization of the argument,
            or the default one.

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
    """Build the dispatch key of a component: its family name and parametrization name.

    The parametrization is taken from the component itself, so a component of a plain family in a
    non-base parametrization is dispatched by that parametrization.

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
    """Build the dispatch key of a family: its name and parametrization name.

    For a family produced by ``family.view(...)`` the parametrization is the one of the view;
    fixed parameters do not affect the key.

    Parameters
    ----------
    family : ParametricFamily
        The family to build the key for.

    Returns
    -------
    DispatchKey
        The first two fields of :func:`~pysatl_mpest.core._components.family_key`: the pair
        ``(family name, parametrization name)``.
    """

    name, parametrization, _ = _components.family_key(family)
    return name, parametrization
