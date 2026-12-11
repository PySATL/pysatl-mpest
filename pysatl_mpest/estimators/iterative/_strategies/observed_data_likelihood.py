"""Observed data log-likelihood maximization strategy.

The numerical objective keeps the interquartile width of a component at least
``min_relative_width * std(X)`` by rejecting narrower candidates with an infinite value,
so the optimizer cannot collapse a component onto a group of equal values of the sample.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


import numpy as np
from pysatl_core.families import ParametricFamilyDistribution
from scipy.special import logsumexp

from ....core import _components
from ....core._numerics import RELATIVE_WIDTH_TOLERANCE
from ....optimizers import Optimizer
from ..pipeline_state import PipelineState
from ..steps import OptimizationBlock

# Unsupported observations contribute a finite penalty instead of freezing the whole objective.
LOG_FLOOR = -1e4


def observed_data_likelihood_strategy(
    component: ParametricFamilyDistribution,
    state: PipelineState,
    block: OptimizationBlock,
    optimizer: Optimizer,
    *,
    min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
) -> tuple[int, dict[str, float]]:
    """Maximize observed data log-likelihood for a component with fixed background.

    The mixture log-density of each observation is bounded below by ``LOG_FLOOR`` to assign a finite
    penalty to unsupported observations instead of freezing the objective. Parameter
    constraint violations or non-finite objectives evaluate to ``+inf``. The target function also evaluates to
    ``+inf`` where the interquartile width of the candidate component is smaller than
    ``min_relative_width * std(X)``, so that the optimizer cannot narrow a component
    below the width bound. A width exactly at the bound is admissible. On a sample without spread
    (``std(X) = 0``) the bound is zero and no positive-width candidate is cut off. Only parameters specified
    by ``block`` are updated, preserving fixed
    view parameters. Posterior responsibilities (``state.H``) are not used.

    Raises
    ------
    ValueError
        If ``block`` specifies parameters that are not free parameters of the component.
    """

    X = state.X
    component_id = block.component_id

    params_to_optimize = block.params_to_update(component)
    if not params_to_optimize:
        return component_id, {}

    mixture = state.curr_mixture
    log_weights = mixture.log_weights

    # Log of the contribution of the other components: the target component is masked out.
    joint = mixture.component_lpdf_matrix(X) + log_weights
    joint[:, component_id] = -np.inf
    log_background = logsumexp(joint, axis=1)

    log_target_weight = log_weights[component_id]
    current = _components.free_parameters(component)
    min_width = min_relative_width * float(np.std(X))

    def target(vector_params: list[float]) -> float:
        try:
            candidate = _components.with_parameters(component, **dict(zip(params_to_optimize, vector_params)))
        except ValueError:
            return np.inf
        if _components.interquartile_width(candidate) < min_width:
            return np.inf
        log_mixture = np.logaddexp(log_background, log_target_weight + _components.lpdf(candidate, X))
        bounded_log_mixture = np.maximum(log_mixture, LOG_FLOOR)
        value = float(-np.sum(bounded_log_mixture))
        return value if np.isfinite(value) else np.inf

    new_params = optimizer.minimize(target, [current[name] for name in params_to_optimize])
    return component_id, {name: float(value) for name, value in zip(params_to_optimize, new_params)}
