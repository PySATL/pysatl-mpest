"""Maximization step strategies for updating mixture component parameters.

A strategy is called as ``strategy(component, state, block, optimizer, min_relative_width=c)`` for the
component ``block.component_id`` and returns ``(component_id, new_params)``. The coefficient ``c`` of the
minimal relative width of a component is keyword-only and defaults to ``RELATIVE_WIDTH_TOLERANCE``.
``new_params`` maps the names of the free parameters to their new values; parameters it omits keep their
values, so an empty dict means the component is left unchanged.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


from typing import Protocol

from pysatl_core.families import ParametricFamilyDistribution

from ....core._numerics import RELATIVE_WIDTH_TOLERANCE
from ....optimizers import Optimizer
from ..pipeline_state import PipelineState
from ..steps.block import OptimizationBlock
from .moments import moments_strategy as _moments_strategy
from .observed_data_likelihood import observed_data_likelihood_strategy as _observed_data_likelihood_strategy
from .q_function import q_function_strategy as _q_function_strategy


class StrategyFunction(Protocol):
    """The signature of an M-step strategy.

    Parameters
    ----------
    component : ParametricFamilyDistribution
        The mixture component to update.
    state : PipelineState
        The pipeline state holding the data and the responsibilities.
    block : OptimizationBlock
        The block describing which parameters of ``component`` to update.
    optimizer : Optimizer
        The optimizer used by numerical strategies.
    min_relative_width : float
        The coefficient ``c`` of the minimal relative width of the component: its interquartile width is
        kept at least ``min_relative_width * std(X)``. Defaults to ``RELATIVE_WIDTH_TOLERANCE``.

    Returns
    -------
    tuple[int, dict[str, float]]
        The component id and a mapping of updated parameter names to new values.
    """

    def __call__(
        self,
        component: ParametricFamilyDistribution,
        state: PipelineState,
        block: OptimizationBlock,
        optimizer: Optimizer,
        /,
        *,
        min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
    ) -> tuple[int, dict[str, float]]: ...


q_function_strategy: StrategyFunction = _q_function_strategy
observed_data_likelihood_strategy: StrategyFunction = _observed_data_likelihood_strategy
moments_strategy: StrategyFunction = _moments_strategy

__all__ = ["StrategyFunction", "moments_strategy", "observed_data_likelihood_strategy", "q_function_strategy"]
