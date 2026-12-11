"""Exact matcher that maximizes the total log-likelihood by the Hungarian algorithm."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np

from ....typings import UnivariateIntArray
from ...exceptions import InitializationError
from ..table import ComponentTable
from ._matching import solve_assignment
from .base import Matcher


class HungarianMatcher(Matcher):
    """Match clusters to families by the maximum sum of the pair log-likelihoods.

    The sum is maximized exactly, so a family may receive a cluster with a lower log-likelihood than another
    cluster would give it. A pair with log-likelihood ``-inf`` is chosen only when no assignment avoids it.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        match
    """

    def _match(self, table: ComponentTable) -> UnivariateIntArray:
        """Return an assignment with the maximum sum of pair log-likelihoods.

        Parameters
        ----------
        table : ComponentTable

        Returns
        -------
        UnivariateIntArray
            Array where element ``j`` is the cluster assigned to family ``j``.

        Raises
        ------
        InitializationError
            If every assignment contains an impossible pair. The message lists the reasons of all impossible
            pairs in the order of families and then clusters.
        """

        k = table.k
        if len(table.groups()) == 1:
            return np.arange(k)

        loglikelihoods = np.array([[table.loglikelihood(j, c) for c in range(k)] for j in range(k)])
        assignment = solve_assignment(-loglikelihoods)
        if assignment is None:
            reasons = "".join(
                f"\n{table.failure(j, c)}" for j in range(k) for c in range(k) if np.isneginf(loglikelihoods[j, c])
            )
            raise InitializationError(
                "No assignment gives every family a suitable cluster. Impossible pairs:" + reasons
            )

        return assignment
