"""Provides strategies for the Maximization-step based on the Q-function.

This module implements the logic for updating component parameters by
maximizing the Q-function (the expected complete-data log-likelihood).
It dispatches on the family and parametrization of the component to provide a generic,
optimization-based approach for any component, as well as specialized, more efficient
analytical solutions for specific ones: the `Normal` family with the ``meanStd``
parametrization and the `Exponential` family with the ``rate`` parametrization.
"""

__author__ = "Danil Totmyanin, Maksim Pastukhov, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


import numpy as np
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_core.types import FamilyName

from ....core import _components
from ....core._numerics import EXPONENTIAL_IQR, NORMAL_IQR, NUMERICAL_TOLERANCE, RELATIVE_WIDTH_TOLERANCE
from ....optimizers import Optimizer
from ..pipeline_state import PipelineState
from ..steps import OptimizationBlock
from ._dispatch import StrategyDispatch

# ------------------------
# Base Q-function strategy
# ------------------------


def _numerical_q_function(
    component: ParametricFamilyDistribution,
    state: PipelineState,
    block: OptimizationBlock,
    optimizer: Optimizer,
    *,
    min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
) -> tuple[int, dict[str, float]]:
    """Maximize the Q-function of a component numerically; the default M-step strategy.

    The target function evaluates to ``+inf`` in two cases: where the parameters
    violate the parametrization constraints, and where the interquartile width of the
    candidate component is smaller than ``min_relative_width * std(X)``, so that
    the optimizer cannot narrow a component below the width bound. A width exactly at
    the bound is admissible, as in the closed-form steps. On a sample without spread
    (``std(X) = 0``) the bound is zero and no positive-width candidate is cut off.

    Parameters
    ----------
    component : ParametricFamilyDistribution
        The mixture component to update.
    state : PipelineState
        The pipeline state holding the data ``X`` and the responsibilities ``H``.
    block : OptimizationBlock
        The block describing which parameters of ``component`` to update.
    optimizer : Optimizer
        The optimizer maximizing the Q-function.
    min_relative_width : float
        The coefficient ``c`` of the minimal relative width: the interquartile width of the component is kept at least
        ``min_relative_width * std(X)``. Defaults to ``RELATIVE_WIDTH_TOLERANCE``.

    Returns
    -------
    tuple[int, dict[str, float]]
        The component id and a mapping of updated parameter names to new values.

    Raises
    ------
    ValueError
        If the responsibility matrix ``H`` is not computed.
    """

    if state.H is None:
        raise ValueError("Responsibility matrix H is not computed.")

    X, H_j = state.X, state.H[:, block.component_id]
    component_id = block.component_id

    params_to_optimize = block.params_to_update(component)
    if not params_to_optimize:
        return component_id, {}

    current = _components.free_parameters(component)
    min_width = min_relative_width * float(np.std(X))

    def target(vector_params: list[float]) -> float:
        try:
            candidate = _components.with_parameters(component, **dict(zip(params_to_optimize, vector_params)))
        except ValueError:
            return np.inf
        if _components.interquartile_width(candidate) < min_width:
            return np.inf
        lpdf_values = _components.lpdf(candidate, X)
        # A point with zero responsibility must not contribute even where the density is zero:
        # 0 * (-inf) is NaN.
        safe_lpdf = np.where(H_j == 0, 0.0, lpdf_values)
        return float(-np.dot(H_j, safe_lpdf))

    new_params = optimizer.minimize(target, [current[name] for name in params_to_optimize])
    return component_id, {name: float(value) for name, value in zip(params_to_optimize, new_params)}


def _exponential_rate(
    component: ParametricFamilyDistribution,
    state: PipelineState,
    block: OptimizationBlock,
    optimizer: Optimizer,
    *,
    min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
) -> tuple[int, dict[str, float]]:
    """Analytical Q-function maximizer for Exponential distribution in rate parametrization.

    ``lambda_`` is bounded above so that the interquartile width of the component is at least
    ``min_relative_width * std(X)``; a larger estimate is lowered to the bound. If no
    admissible value exists (a sample without spread and a non-positive weighted mean), ``lambda_``
    is kept. A component whose total responsibility is at most NUMERICAL_TOLERANCE is not updated.
    """

    if state.H is None:
        raise ValueError("Responsibility matrix H is not computed.")

    X = state.X
    H_j = state.H[:, block.component_id]

    params_to_optimize = block.params_to_update(component)
    new_params: dict[str, float] = {}

    N_j = np.sum(H_j)

    # If the component has negligible responsibility, do not update its parameters.
    if N_j <= NUMERICAL_TOLERANCE:
        return block.component_id, {}

    # Update lambda (rate) if it's in the optimization block
    if "lambda_" in params_to_optimize:
        weighted_mean = float(np.dot(H_j, X) / N_j)
        sample_spread = float(np.std(X))

        rate = 1.0 / weighted_mean if weighted_mean > 0 else np.inf
        upper_bound = EXPONENTIAL_IQR / (min_relative_width * sample_spread) if sample_spread > 0 else np.inf
        lambda_j = min(rate, upper_bound)

        if np.isfinite(lambda_j):
            new_params["lambda_"] = float(lambda_j)
        else:
            # On a sample without spread and with a non-positive weighted mean
            # there is no admissible maximum: keep the current rate.
            new_params["lambda_"] = _components.free_parameters(component)["lambda_"]

    return block.component_id, new_params


# ----------------------------
# Normal distribution strategy
# ----------------------------


def _normal_mean_std(
    component: ParametricFamilyDistribution,
    state: PipelineState,
    block: OptimizationBlock,
    optimizer: Optimizer,
    *,
    min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
) -> tuple[int, dict[str, float]]:
    """Analytical Q-function maximizer for Normal distribution in meanStd parametrization.

    ``sigma`` is bounded below so that the interquartile width of the component is at least
    ``min_relative_width * std(X)``; a narrower estimate is raised to the bound. If no
    admissible value exists (a sample without spread and zero weighted variance), ``sigma`` is kept.
    A component whose total responsibility is at most NUMERICAL_TOLERANCE is not updated.
    """

    if state.H is None:
        raise ValueError("Responsibility matrix H is not computed.")

    X = state.X
    H_j = state.H[:, block.component_id]

    params_to_optimize = block.params_to_update(component)
    new_params: dict[str, float] = {}

    N_j = np.sum(H_j)

    # If the component has negligible responsibility, do not update its parameters.
    if N_j <= NUMERICAL_TOLERANCE:
        return block.component_id, {}

    current = _components.all_parameters(component)

    # Update mean (mu) if it's in the optimization block
    if "mu" in params_to_optimize:
        weighted_sum_X = np.dot(H_j, X)
        new_params["mu"] = float(weighted_sum_X / N_j)

    # Update std (sigma) if it's in the optimization block
    if "sigma" in params_to_optimize:
        # Use the newly computed mean if available, otherwise use the existing one.
        mu = new_params.get("mu", current["mu"])

        # Calculate the weighted variance
        weighted_sum_sq_diff = np.dot(H_j, (X - mu) ** 2)

        new_variance = weighted_sum_sq_diff / N_j

        sample_spread = float(np.std(X))
        sigma_j = max(float(np.sqrt(new_variance)), min_relative_width * sample_spread / NORMAL_IQR)

        if sigma_j > 0:
            new_params["sigma"] = float(sigma_j)
        else:
            # On a sample without spread and with zero weighted variance there is no
            # admissible maximum: keep the current sigma.
            new_params["sigma"] = current["sigma"]

    return block.component_id, new_params


# --------
# Dispatch
# --------

# The implementations are plain functions and are registered by a call, not by a decorator:
# the mutation testing tool does not mutate decorated functions.
q_function_strategy = StrategyDispatch(
    _numerical_q_function,
    name="q_function_strategy",
    doc="""M-step strategy based on maximizing the Q-function.

Selects the implementation by the family and parametrization of the component.
Analytical solutions are registered for the ``Normal`` family with the
``meanStd`` parametrization and the ``Exponential`` family with the ``rate``
parametrization. Both the analytical updates and the numerical fallback keep the
interquartile width of the component at least ``min_relative_width * std(X)``:
the numerical variant rejects narrower candidates with an infinite target value.
For any other pair the parameters requested in ``block`` are maximized numerically
by ``optimizer`` over the expected complete-data log-likelihood; points violating
parametrization constraints are rejected with an infinite target value.

Parameters
----------
component : ParametricFamilyDistribution
    The mixture component to update.
state : PipelineState
    The pipeline state holding the data ``X`` and the responsibilities ``H``.
block : OptimizationBlock
    The block describing which parameters of ``component`` to update.
optimizer : Optimizer
    The optimizer used by the numerical fallback.
min_relative_width : float
    The coefficient ``c`` of the minimal relative width; the default is ``RELATIVE_WIDTH_TOLERANCE``.

Returns
-------
tuple[int, dict[str, float]]
    The component id and a mapping of updated parameter names to new values.
""",
)
q_function_strategy.register(FamilyName.EXPONENTIAL, "rate")(_exponential_rate)
q_function_strategy.register(FamilyName.NORMAL, "meanStd")(_normal_mean_std)
