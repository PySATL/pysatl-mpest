"""Abstract base class for pipeline stopping criteria."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod

from .pipeline_state import PipelineState


class Breakpointer(ABC):
    """Abstract base class for pipeline stopping conditions.

    :meth:`check` is called once per iteration, after pruning. The pipeline stops at the first breakpointer
    that returns True, so the breakpointers after it are not called in that iteration.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        check
        reset
    """

    @abstractmethod
    def check(self, state: PipelineState) -> bool:
        """Evaluate whether the pipeline should stop.

        Parameters
        ----------
        state : PipelineState
            Current state after step execution and pruning. The previous and the current mixture may have
            different numbers of components.

        Returns
        -------
        bool
            True if the pipeline should stop, False otherwise.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset the state accumulated by :meth:`check`.

        :meth:`Pipeline.fit` calls this method before the first iteration.
        """
