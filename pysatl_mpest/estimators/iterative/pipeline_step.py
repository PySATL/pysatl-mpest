"""Abstract base class for iterative pipeline processing steps."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod

from .pipeline_state import PipelineState


class PipelineStep(ABC):
    """Abstract base class for a single processing step in an iterative pipeline.

    Attributes
    ----------
    available_next_steps : list[type[PipelineStep]]
        Step types that may immediately follow this step.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        run
        clear_after_prune
        reset
    """

    @property
    @abstractmethod
    def available_next_steps(self) -> list[type["PipelineStep"]]:
        """list[type[PipelineStep]]: Step types that may immediately follow this step."""

    @abstractmethod
    def run(self, state: PipelineState) -> PipelineState:
        """Execute the step on the pipeline state and return the updated state.

        A step reports a failure by setting ``state.error``, which stops the pipeline with a warning.

        Parameters
        ----------
        state : PipelineState
            Current pipeline state.

        Returns
        -------
        PipelineState
            Updated pipeline state.
        """

    @abstractmethod
    def clear_after_prune(self, removed_components_indices: list[int]) -> None:
        """Clean up the step state for the components removed during pruning.

        The surviving components are renumbered from 0; the state indexed by component is re-indexed accordingly.

        Parameters
        ----------
        removed_components_indices : list[int]
            Ascending indices of removed components relative to the mixture before this removal.
        """

    @abstractmethod
    def reset(self) -> None:
        """Return the step to its state after construction.

        :meth:`Pipeline.fit` calls this method on every step before the first iteration.
        """
