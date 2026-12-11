"""Matcher that keeps the correspondence between family and cluster indices chosen by the user."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np

from ....typings import UnivariateIntArray
from ..table import ComponentTable
from .base import Matcher


class IdentityMatcher(Matcher):
    """Assign family ``j`` the cluster ``j`` without comparing log-likelihoods.

    Identical families are not reordered, and an impossible pair is not avoided: it is reported when the mixture
    is assembled.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        match
    """

    def _match(self, table: ComponentTable) -> UnivariateIntArray:
        """Return the identity assignment."""

        return np.arange(table.k)

    def _order(self, assignment: UnivariateIntArray, table: ComponentTable) -> UnivariateIntArray:
        """Return the assignment unchanged."""

        return assignment
