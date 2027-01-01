"""Classification Expectation-Maximization (CEM) estimator."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2027 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


from collections.abc import Sequence

from numpy.typing import ArrayLike

from .._validation import check_positive_float
from ..core import MixtureModel
from ..core._numerics import RELATIVE_WIDTH_TOLERANCE
from ..optimizers import Optimizer
from .base_estimator import BaseEstimator
from .iterative import (
    Breakpointer,
    ExpectationStep,
    MaximizationStep,
    MaximizationStrategy,
    OptimizationBlock,
    Pipeline,
    Pruner,
    WeightsStep,
)
from .iterative._iteration_history import IterationsHistory


class CEM(BaseEstimator):
    """Classification Expectation-Maximization (CEM) estimator.

    Works as :class:`EM`, but assigns every point entirely to its most likely component. The estimates of overlapping
    components are biased, so the result is mostly used as a start of :class:`EM`. A component that has lost all its
    points stays in the mixture with a negligible weight unless a pruner removes it.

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

    def fit(self, X: ArrayLike, mixture: MixtureModel, once_in_iterations: int = 1) -> MixtureModel:
        """Fit mixture model parameters using the CEM algorithm.

        Parameters
        ----------
        X : ArrayLike
            Input data sample.
        mixture : MixtureModel
            Initial mixture model; it is not modified.
        once_in_iterations : int, optional
            Iteration recording frequency in :attr:`history`. Defaults to 1.

        Returns
        -------
        MixtureModel
            Fitted mixture model.

        Raises
        ------
        ValueError
            If the starting mixture is invalid for the sample; see
            :meth:`BaseEstimator.fit <pysatl_mpest.estimators.BaseEstimator.fit>`.
        """

        # No parameter names: every free parameter of a component is optimized; fixed parameters keep their values.
        blocks = [OptimizationBlock(i, None, MaximizationStrategy.QFUNCTION) for i in range(mixture.n_components)]

        pipeline: Pipeline = Pipeline(
            [
                ExpectationStep(is_soft=False),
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
