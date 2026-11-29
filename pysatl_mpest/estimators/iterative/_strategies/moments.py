"""Provides strategies for the Maximization-step based on the Method of Moments.

This module implements the logic for updating component parameters by
equating theoretical moments of the distribution to the empirical weighted
moments of the data. It dispatches on the family and parametrization of the component to provide a generic
interface that can be specialized for specific distribution types.
"""

__author__ = "Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


import numpy as np
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_core.types import FamilyName
from scipy import stats

from ....core import _components
from ....core._numerics import NUMERICAL_TOLERANCE, RELATIVE_WIDTH_TOLERANCE
from ....optimizers import Optimizer
from ..pipeline_state import PipelineState
from ..steps import OptimizationBlock
from ._dispatch import FamilyDispatch

# Interquartile range ppf(0.75) - ppf(0.25) of the standard normal distribution.
_NORMAL_IQR = float(2 * stats.norm.ppf(0.75))
# Interquartile range ppf(0.75) - ppf(0.25) of the standard exponential distribution.
_EXPONENTIAL_IQR = float(np.log(3))

# ------------------------
# Base Moments strategy
# ------------------------


def _not_implemented(
    component: ParametricFamilyDistribution,
    state: PipelineState,
    block: OptimizationBlock,
    optimizer: Optimizer,
) -> tuple[int, dict[str, float]]:
    raise NotImplementedError(
        f"Moments strategy is not implemented for the '{component.parametrization_name}' "
        f"parametrization of the '{component.family_name}' family."
    )


def _exponential_rate(
    component: ParametricFamilyDistribution, state: PipelineState, block: OptimizationBlock, optimizer: Optimizer
) -> tuple[int, dict[str, float]]:
    """Update Exponential rate parameter using weighted first moment.

    The interquartile width of the component is not allowed below
    ``RELATIVE_WIDTH_TOLERANCE * std(X)``, so the rate is bounded from above: a too fast
    component is slowed down exactly to the bound, which is the maximum of the Q-function
    under this constraint. On a sample without spread the bound degenerates, and the parameter
    is kept only if the moments are exactly zero: with a non-positive weighted mean there is no
    admissible value, so the current ``lambda_`` is returned. A component whose total
    responsibility is within NUMERICAL_TOLERANCE of zero is not updated.
    """

    if state.H is None:
        raise ValueError("Responsibility matrix H is not computed.")

    X = state.X
    H_j = state.H[:, block.component_id]

    params_to_optimize = block.params_to_update(component)
    new_params: dict[str, float] = {}

    N_j = np.sum(H_j)

    # If the component has negligible responsibility, do not update its parameters.
    if np.isclose(N_j, 0.0, atol=NUMERICAL_TOLERANCE):
        return block.component_id, {}

    # Update lambda (rate) if it's in the optimization block
    if "lambda_" in params_to_optimize:
        weighted_mean = float(np.dot(H_j, X) / N_j)
        sample_spread = float(np.std(X))

        rate = 1.0 / weighted_mean if weighted_mean > 0 else np.inf
        upper_bound = _EXPONENTIAL_IQR / (RELATIVE_WIDTH_TOLERANCE * sample_spread) if sample_spread > 0 else np.inf
        lambda_j = min(rate, upper_bound)

        if np.isfinite(lambda_j):
            new_params["lambda_"] = float(lambda_j)
        else:
            # On a sample without spread and with a non-positive weighted mean
            # there is no admissible value: keep the current rate.
            new_params["lambda_"] = _components.free_parameters(component)["lambda_"]

    return block.component_id, new_params


# ---------------------------------
# Normal distribution strategy
# ---------------------------------


def _normal_mean_std(
    component: ParametricFamilyDistribution, state: PipelineState, block: OptimizationBlock, optimizer: Optimizer
) -> tuple[int, dict[str, float]]:
    """Update Normal parameters (mu, sigma) using weighted moments.

    The interquartile width of the component is not allowed below
    ``RELATIVE_WIDTH_TOLERANCE * std(X)``: a too narrow ``sigma`` is lifted exactly to the
    bound, which is the maximum of the Q-function under this constraint. On a sample without
    spread the bound degenerates, and the parameter is kept only if the moments are exactly
    zero: with zero weighted variance there is no admissible value, so the current ``sigma``
    is returned. A component whose total responsibility is within NUMERICAL_TOLERANCE of zero
    is not updated.
    """

    if state.H is None:
        raise ValueError("Responsibility matrix H is not computed.")

    X = state.X
    H_j = state.H[:, block.component_id]

    params_to_optimize = block.params_to_update(component)
    new_params: dict[str, float] = {}

    N_j = np.sum(H_j)

    # If the component has negligible responsibility, do not update its parameters.
    if np.isclose(N_j, 0.0, atol=NUMERICAL_TOLERANCE):
        return block.component_id, {}

    current = _components.all_parameters(component)

    if "mu" in params_to_optimize:
        new_loc = float(np.average(X, weights=H_j))
        new_params["mu"] = new_loc
    else:
        new_loc = current["mu"]

    if "sigma" in params_to_optimize:
        new_variance = np.average((X - new_loc) ** 2, weights=H_j)

        sample_spread = float(np.std(X))
        sigma_j = max(float(np.sqrt(new_variance)), RELATIVE_WIDTH_TOLERANCE * sample_spread / _NORMAL_IQR)

        if sigma_j > 0:
            new_params["sigma"] = float(sigma_j)
        else:
            # On a sample without spread and with zero weighted variance there is no
            # admissible value: keep the current sigma.
            new_params["sigma"] = current["sigma"]

    return block.component_id, new_params


# --------
# Dispatch
# --------

# The implementations are plain functions and are registered by a call, not by a decorator:
# the mutation testing tool does not mutate decorated functions.
moments_strategy = FamilyDispatch(
    _not_implemented,
    name="moments_strategy",
    doc="""M-step strategy based on the Method of Moments.

Selects the implementation by the family and parametrization of the component.
Analytical moment matching is registered for the ``Normal`` family with the
``meanStd`` parametrization and the ``Exponential`` family with the ``rate``
parametrization. The analytical updates keep the interquartile width of the
component from falling below ``RELATIVE_WIDTH_TOLERANCE * std(X)``: a too narrow
component is widened exactly to the bound, and on a sample without spread the
parameter is kept only if the moments are exactly zero. No fallback exists for
other pairs.

Parameters
----------
component : ParametricFamilyDistribution
    The mixture component to update.
state : PipelineState
    The pipeline state holding the data ``X`` and the responsibilities ``H``.
block : OptimizationBlock
    The block describing which parameters of ``component`` to update.
optimizer : Optimizer
    The optimizer passed to the strategy; unused by the analytical
    implementations.

Returns
-------
tuple[int, dict[str, float]]
    The component id and a mapping of updated parameter names to new values.

Raises
------
NotImplementedError
    If nothing is registered for the family and parametrization of the
    component.
""",
)
moments_strategy.register(FamilyName.EXPONENTIAL, "rate")(_exponential_rate)
moments_strategy.register(FamilyName.NORMAL, "meanStd")(_normal_mean_std)
