"""Expectation-Conditional Maximization (ECM) estimator."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


from collections.abc import Mapping, Sequence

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


class ECM(BaseEstimator):
    """Expectation-Conditional Maximization (ECM) estimator.

    Maximizes the Q-function over the parameter groups given to :meth:`fit`. Without groups, the free
    parameters of each component are optimized jointly, as in :class:`EM`.

    Parameters
    ----------
    breakpointers : Sequence[Breakpointer]
        Stopping criteria for the iterative pipeline.
    pruners : Sequence[Pruner]
        Component pruning strategies applied during iterations.
    optimizer : Optimizer
        Numerical optimizer used in maximization steps.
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
    min_relative_width : float
        The validated ``min_relative_width``.
    history : IterationsHistory
        Recorded iteration snapshots of the last :meth:`fit`.

    Raises
    ------
    TypeError
        If ``min_relative_width`` is a ``bool`` or not a real number.
    ValueError
        If ``min_relative_width`` is NaN, infinite, or not positive.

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
        *,
        min_relative_width: float = RELATIVE_WIDTH_TOLERANCE,
    ) -> None:
        self.breakpointers = list(breakpointers)
        self.pruners = list(pruners)
        self.optimizer = optimizer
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

    def fit(
        self,
        X: ArrayLike,
        mixture: MixtureModel,
        once_in_iterations: int = 1,
        *,
        parameter_groups: Mapping[int, Sequence[set[str]]] | None = None,
    ) -> MixtureModel:
        """Fit mixture model parameters using the ECM algorithm.

        Parameters
        ----------
        X : ArrayLike
            Input data sample.
        mixture : MixtureModel
            Initial mixture model; it is not modified.
        once_in_iterations : int, optional
            Iteration recording frequency in :attr:`history`. Defaults to 1.
        parameter_groups : Mapping[int, Sequence[set[str]]] | None, optional
            Component indices mapped to ordered groups of free parameter names. Each component's groups
            must partition its free parameters. Components without an entry are optimized jointly.
            Defaults to None.

        Returns
        -------
        MixtureModel
            Fitted mixture model.

        Raises
        ------
        ValueError
            If a component index is invalid or its groups do not partition its free parameters.
            Also if the starting mixture is invalid for the sample; see
            :meth:`BaseEstimator.fit <pysatl_mpest.estimators.BaseEstimator.fit>`.
        """

        blocks = build_optimization_blocks(
            mixture, parameter_groups, [MaximizationStrategy.QFUNCTION] * mixture.n_components
        )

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
