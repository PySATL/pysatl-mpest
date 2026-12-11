"""Pruner for removing mixture components with small weights."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


import numpy as np

from ....typings import Scalar
from ..pipeline_state import PipelineState
from ..pruner import Pruner


class PriorThresholdPruner(Pruner):
    """Component pruner based on a prior weight threshold.

    Removes the components whose weight is strictly below ``threshold``, always keeping at least one component.
    The weights of the remaining components are renormalized.

    Parameters
    ----------
    threshold : Scalar
        Minimum weight to retain a component. Must be strictly between 0 and 1.

    Attributes
    ----------
    threshold : float
        Configured weight threshold.

    Raises
    ------
    ValueError
        If ``threshold`` is not in the exclusive range (0, 1).

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        prune
    """

    def __init__(self, threshold: Scalar) -> None:
        self.threshold = float(threshold)
        if not (0 < self.threshold < 1):
            raise ValueError("Threshold must be between 0 and 1.")

    def prune(self, state: PipelineState) -> tuple[PipelineState, list[int]]:
        """Remove the components whose weight is below the threshold, keeping at least one component.

        If every weight is below the threshold, the component with the largest weight is kept; on a tie, the one with
        the smallest index.
        The mixture in ``state`` is not modified.

        Parameters
        ----------
        state : PipelineState
            Current pipeline state.

        Returns
        -------
        tuple[PipelineState, list[int]]
            The updated pipeline state and the sorted indices of the removed components.
        """

        mixture = state.curr_mixture
        n = mixture.n_components

        to_remove = [i for i, w in enumerate(mixture.weights) if w < self.threshold]

        if len(to_remove) == n:
            to_remove.remove(int(np.argmax(mixture.weights)))

        if not to_remove:
            return (state, [])

        new_mixture = mixture
        for i in sorted(to_remove, reverse=True):
            new_mixture = new_mixture.without_component(i)

        new_state = PipelineState(
            X=state.X, H=state.H, prev_mixture=state.prev_mixture, curr_mixture=new_mixture, error=state.error
        )

        return (new_state, sorted(to_remove))
