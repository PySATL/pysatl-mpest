"""Abstract matcher of clusters and distribution families with the template method ``match``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from typing import final

import numpy as np
from numpy.typing import ArrayLike

from ....typings import UnivariateIntArray
from .._table._validation import validate_permutation
from ..table import ComponentTable
from ._matching import order_identical


class Matcher(ABC):
    """Decide which cluster is assigned to which distribution family.

    Subclasses implement ``_match`` and take all values from the component table. Override the hook ``_order``
    only to define the order of identical families in another way.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        match
    """

    @final
    def match(self, table: ComponentTable) -> UnivariateIntArray:
        """Match clusters to families and order identical families.

        Calls ``_match``, checks that it returned a permutation and passes the result to ``_order``.
        Do not override this method.

        Parameters
        ----------
        table : ComponentTable

        Returns
        -------
        UnivariateIntArray
            Permutation where ``assignment[j]`` is the cluster of family ``j``; identical families are
            ordered by ``_order``.

        Raises
        ------
        ValueError
            If ``_match`` did not return a permutation of ``0…k-1``; the message contains the returned value.
        """

        return self._order(_checked_assignment(self._match(table), table.k), table)

    @abstractmethod
    def _match(self, table: ComponentTable) -> UnivariateIntArray:
        """Return the cluster assigned to every family.

        The order of clusters within a group of identical families may be arbitrary: :meth:`match` orders it.

        Parameters
        ----------
        table : ComponentTable

        Returns
        -------
        UnivariateIntArray
            Array where element ``j`` is the cluster assigned to family ``j``.
        """

    def _order(self, assignment: UnivariateIntArray, table: ComponentTable) -> UnivariateIntArray:
        """Order the clusters of identical families by increasing cluster mean.

        Parameters
        ----------
        assignment : UnivariateIntArray
            Assignment returned by ``_match``.
        table : ComponentTable

        Returns
        -------
        UnivariateIntArray
            New array with the order inside every group of identical families.
        """

        return order_identical(assignment, table.groups(), table.cluster_means())


def _checked_assignment(assignment: ArrayLike, k: int) -> UnivariateIntArray:
    """Return the result of ``_match`` as an array after checking that it is a permutation."""

    received = np.asarray(assignment)
    validate_permutation(received, k)
    return received
