"""Expectation-Conditional Maximization Either (ECME) estimator."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


from collections.abc import Mapping, Sequence
from typing import Literal

from numpy.typing import ArrayLike

from .._validation import check_positive_float
from ..core import MixtureModel
from ..core._numerics import RELATIVE_WIDTH_TOLERANCE
from ..optimizers import Optimizer
from ._parameter_groups import build_optimization_blocks
from .base_estimator import BaseEstimator
from .iterative import (
    Breakpointer,
    ExpectationStep,
    MaximizationStep,
    MaximizationStrategy,
    Pipeline,
    Pruner,
    WeightsStep,
)
from .iterative._iteration_history import IterationsHistory


class ECME(BaseEstimator):
    """Expectation-Conditional Maximization Either (ECME) estimator.

    Optimizes the free parameters of each component by the Q-function or by the observed-data likelihood
    (ODL), keeping fixed parameters. The Q-function blocks run before the ODL blocks.

    Parameters
    ----------
    breakpointers : Sequence[Breakpointer]
        Stopping criteria for the iterative pipeline.
    pruners : Sequence[Pruner]
        Component pruning strategies applied during iterations.
    optimizer : Optimizer
        Numerical optimizer used in maximization steps.
    default_strategy : Literal["q-func", "odl"], optional
        Strategy for components not listed in :meth:`fit`. Defaults to "odl".
    min_relative_width : float, default RELATIVE_WIDTH_TOLERANCE
        Smallest interquartile width of a component as a fraction of ``std(X)``; see
        :ref:`user-guide-width-bound`.

    Attributes
    ----------
    breakpointers : list[Breakpointer]
        Configured stopping criteria.
    pruners : list[Pruner]
        Configured component pruning strategies.
    optimizer : Optimizer
        Numerical optimizer instance.
    default_strategy_name : str
        Name of the default strategy ("q-func" or "odl").
    min_relative_width : float
        The validated ``min_relative_width``.
    history : IterationsHistory
        Recorded iteration snapshots of the last :meth:`fit`.

    Raises
    ------
    ValueError
        If ``default_strategy`` is neither ``'odl'`` nor ``'q-func'``, or if ``min_relative_width`` is NaN,
        infinite, or not positive.
    TypeError
        If ``min_relative_width`` is a ``bool`` or not a real number.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        fit
    """

    def __init__(
        self,
        breakpointers: Sequence[Breakpointer],
        pruners: Sequence[Pruner],
        optimizer: Optimizer,
        default_strategy: Literal["q-func", "odl"] = "odl",
        *,
        min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
    ):
        self.breakpointers = list(breakpointers)
        self.pruners = list(pruners)
        self.optimizer = optimizer

        if default_strategy not in ("odl", "q-func"):
            raise ValueError(f"Unknown default_strategy '{default_strategy}'. Expected 'odl' or 'q-func'.")

        self.default_strategy_name = default_strategy
        self.min_relative_width: float = check_positive_float(min_relative_width, "min_relative_width")

        self._history: IterationsHistory | None = None

    @property
    def history(self) -> IterationsHistory:
        """IterationsHistory: Recorded history of the last :meth:`fit`.

        Raises
        ------
        AttributeError
            If accessed before ``fit`` has been called.
        """

        if self._history is None:
            raise AttributeError("History is not available. Call the 'fit' method first.")
        return self._history

    def _normalize_indices(self, indices: Sequence[int] | int | None) -> set[int]:
        if indices is None:
            return set()
        if isinstance(indices, int):
            return {indices}
        return set(indices)

    def _validate_indices(self, indices: set[int], n_components: int) -> None:
        for idx in indices:
            if idx < 0:
                raise ValueError(f"Component index {idx} is negative; component indices must be non-negative.")
            if idx >= n_components:
                raise ValueError(f"Component index {idx} is out of bounds for mixture size {n_components}.")

    def fit(
        self,
        X: ArrayLike,
        mixture: MixtureModel,
        q_indices_raw: Sequence[int] | int | None = None,
        odl_indices_raw: Sequence[int] | int | None = None,
        once_in_iterations: int = 1,
        *,
        parameter_groups: Mapping[int, Sequence[set[str]]] | None = None,
    ) -> MixtureModel:
        """Fit mixture model parameters using the ECME algorithm.

        Parameters
        ----------
        X : ArrayLike
            Input data sample.
        mixture : MixtureModel
            Initial mixture model; it is not modified.
        q_indices_raw : Sequence[int] | int | None, optional
            Component indices optimized by the Q-function.
        odl_indices_raw : Sequence[int] | int | None, optional
            Component indices optimized by the observed-data likelihood.
        once_in_iterations : int, optional
            Iteration recording frequency in :attr:`history`. Defaults to 1.
        parameter_groups : Mapping[int, Sequence[set[str]]] | None, optional
            Component indices mapped to ordered groups of free parameter names, as in
            :meth:`ECM.fit <pysatl_mpest.estimators.ECM.fit>`. Groups use the strategy of their component.
            Defaults to None.

        Returns
        -------
        MixtureModel
            Fitted mixture model.

        Raises
        ------
        ValueError
            If a component index is invalid or is listed for both strategies, or if its groups do not
            partition its free parameters. Also if the starting mixture is invalid for the sample; see
            :meth:`BaseEstimator.fit <pysatl_mpest.estimators.BaseEstimator.fit>`.
        """

        n_components = mixture.n_components

        q_indices = self._normalize_indices(q_indices_raw)
        odl_indices = self._normalize_indices(odl_indices_raw)
        self._validate_indices(q_indices, n_components)
        self._validate_indices(odl_indices, n_components)

        intersection = q_indices.intersection(odl_indices)
        if intersection:
            raise ValueError(f"Indices {intersection} specified for both Q-function and ODL strategies.")

        default_enum = (
            MaximizationStrategy.OBSERVED_DATA_LIKELIHOOD
            if self.default_strategy_name == "odl"
            else MaximizationStrategy.QFUNCTION
        )

        strategies = [default_enum] * n_components
        for index in q_indices:
            strategies[index] = MaximizationStrategy.QFUNCTION
        for index in odl_indices:
            strategies[index] = MaximizationStrategy.OBSERVED_DATA_LIKELIHOOD

        blocks = build_optimization_blocks(mixture, parameter_groups, strategies)
        blocks.sort(key=lambda block: block.maximization_strategy is not MaximizationStrategy.QFUNCTION)

        pipeline: Pipeline = Pipeline(
            [
                ExpectationStep(),
                WeightsStep(),
                MaximizationStep(blocks, self.optimizer, min_relative_width=self.min_relative_width),
            ],
            self.breakpointers,
            self.pruners,
            once_in_iterations,
        )

        result = pipeline.fit(X, mixture)
        self._history = pipeline.history
        return result
