"""Stopping strategy based on mixture log-likelihood convergence."""

__author__ = "Maksim Pastukhov"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


import warnings

import numpy as np
from numpy.typing import NDArray

from ....typings import Scalar
from ..breakpointer import Breakpointer
from ..pipeline_state import PipelineState


class LikelihoodBreakpointer(Breakpointer):
    """Stops the pipeline when the log-likelihood of the mixture converges.

    The pipeline stops when the change of the log-likelihood over the observations inside the support of
    the mixture is less than ``threshold``. Observations outside the support are not summed, so the sum can
    be finite when ``mixture.loglikelihood(X)`` is ``-inf``.

    Parameters
    ----------
    threshold : Scalar
        The convergence threshold for the log-likelihood difference. Must be positive.

    Attributes
    ----------
    threshold : Scalar
        The convergence threshold.

    Raises
    ------
    ValueError
        If `threshold` is not greater than 0.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        check
        reset
    """

    threshold: Scalar

    def __init__(self, threshold: Scalar) -> None:
        self._validate(threshold)
        self.threshold = threshold
        self._likelihood_old: float | None = None
        self._support_mask_old: NDArray[np.bool_] | None = None

    def _validate(self, threshold: Scalar) -> None:
        if threshold <= 0.0:
            raise ValueError("The threshold must be greater than 0")

    def check(self, state: PipelineState) -> bool:
        """Check the convergence of the log-likelihood over the supported observations.

        Parameters
        ----------
        state : PipelineState
            The current state of the pipeline, with ``curr_mixture`` and ``X``.

        Returns
        -------
        bool
            True when the log-likelihood has converged or cannot be evaluated; False otherwise.

        Warns
        -----
        RuntimeWarning
            If no observation is inside the support or the sum is non-finite.
        """
        lpdf = np.asarray(state.curr_mixture.lpdf(state.X), dtype=np.float64)
        # Zero-density observations have no E-step responsibilities and do not contribute here.
        support_mask = ~np.isneginf(lpdf)
        in_support = lpdf[support_mask]
        likelihood_new = float(np.sum(in_support))

        if in_support.size == 0 or not np.isfinite(likelihood_new):
            warnings.warn(
                "The log-likelihood cannot be evaluated: no data point is inside the support of the mixture "
                "or the log-density is not finite. Stopping the pipeline.",
                RuntimeWarning,
                stacklevel=2,
            )
            return True

        if (
            self._likelihood_old is None
            or self._support_mask_old is None
            or not np.array_equal(support_mask, self._support_mask_old)
        ):
            self._likelihood_old = likelihood_new
            self._support_mask_old = support_mask.copy()
            return False

        if abs(likelihood_new - self._likelihood_old) < self.threshold:
            return True

        self._likelihood_old = likelihood_new
        return False

    def reset(self) -> None:
        """Clear the stored log-likelihood and support mask."""
        self._likelihood_old = None
        self._support_mask_old = None
