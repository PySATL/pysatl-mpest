"""Provides M-step strategies selected by the family and parametrization of a component.

:class:`StrategyDispatch` is a :class:`~pysatl_mpest.core._dispatch.FamilyDispatch` keyed by the
component that can be called as the strategy itself: ``strategy(component, state, block, optimizer)``.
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

    A call selects the implementation by its first argument, the component, and passes it all the
    arguments of the call. ``P`` are the parameters after the component, ``R`` is the result.
    The default implementation is mandatory.

    Parameters
    ----------
    default : Callable[Concatenate[ParametricFamilyDistribution, P], R]
        The implementation for an unregistered key.
    name : str
        ``__name__`` and ``__qualname__`` of the strategy.
    doc : str
        The docstring of the strategy, shown by ``help()``.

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
            The mixture component; also the first argument of the implementation.
        *args : P.args
            Positional arguments of the implementation after the component.
        **kwargs : P.kwargs
            Keyword arguments of the implementation.

        Returns
        -------
        R
            The result of the selected implementation.
        """

        return self.dispatch(component)(component, *args, **kwargs)
