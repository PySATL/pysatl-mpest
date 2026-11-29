"""Provides M-step strategies dispatched by the family and parametrization of a component.

An M-step strategy is a :class:`~pysatl_mpest.core._dispatch.FamilyDispatch` whose key is taken
from the component and whose default implementation is mandatory: an unregistered pair receives
the default implementation. :class:`StrategyDispatch` adds calling the dispatcher as a function,
``strategy(component, state, block, optimizer)``, and explicit ``__name__``, ``__qualname__`` and
``__doc__`` so that ``help()`` describes the strategy as a whole.

Why this selection cannot use `functools.singledispatch` and why registrations are made by calling
the function returned by :meth:`~pysatl_mpest.core._dispatch.FamilyDispatch.register` is explained
in the module docstring of :mod:`pysatl_mpest.core._dispatch`.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable
from typing import Concatenate

from pysatl_core.families import ParametricFamilyDistribution

from ....core._dispatch import FamilyDispatch, component_dispatch_key


class StrategyDispatch[**P, R](
    FamilyDispatch[ParametricFamilyDistribution, Callable[Concatenate[ParametricFamilyDistribution, P], R]]
):
    """An M-step strategy whose implementation is selected by the family and parametrization of a component.

    The first argument of a call must be a component of the mixture. The selected implementation
    receives that component followed by the positional and keyword arguments of the call.
    :meth:`register`, :meth:`supports` and :meth:`dispatch` are inherited without overriding from
    :class:`~pysatl_mpest.core._dispatch.FamilyDispatch`.

    Parameters
    ----------
    default : Callable[Concatenate[ParametricFamilyDistribution, P], R]
        The implementation used when nothing is registered for the family and parametrization
        of the component.
    name : str
        The dispatcher's own ``__name__`` and ``__qualname__``.
    doc : str
        The dispatcher's own docstring, describing the whole dispatch and shown by ``help()``.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        register
        supports
        dispatch
    """

    __name__: str
    __qualname__: str
    __doc__: str

    def __init__(
        self,
        default: Callable[Concatenate[ParametricFamilyDistribution, P], R],
        *,
        name: str,
        doc: str,
    ) -> None:
        super().__init__(component_dispatch_key, default)
        self.__name__ = name
        self.__qualname__ = name
        self.__doc__ = doc

    def __call__(self, component: ParametricFamilyDistribution, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the implementation selected for the component.

        Parameters
        ----------
        component : ParametricFamilyDistribution
            The mixture component to pass to the selected implementation.
        *args : P.args
            Positional arguments passed to the selected implementation after the component.
        **kwargs : P.kwargs
            Keyword arguments passed to the selected implementation.

        Returns
        -------
        R
            The result of the selected implementation.
        """

        return self.dispatch(component)(component, *args, **kwargs)
