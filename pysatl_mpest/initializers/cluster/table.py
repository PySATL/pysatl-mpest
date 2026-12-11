"""Contract of the component table: what a matcher may ask about the pairs of families and clusters."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import Protocol

from ...typings import UnivariateFloatArray


class ComponentTable(Protocol):
    """Read-only view of the components estimated for pairs of a family and a cluster.

    Attributes
    ----------
    k : int
        Number of families, equal to the number of clusters.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        groups
        cluster_means
        loglikelihood
        failure
    """

    @property
    def k(self) -> int:
        """int: Number of families, equal to the number of clusters."""

    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the groups of identical families as tuples of family indices.

        Families are identical when their keys (name, parametrization and fixed parameters) are equal.
        Groups follow the order of the first occurrence; indices inside a group are ascending.

        Returns
        -------
        tuple of tuple of int
            Groups of family indices; every index belongs to exactly one group.
        """

    def cluster_means(self) -> UnivariateFloatArray:
        """Return the means of the clusters, indexed by the column of the partition.

        Returns
        -------
        UnivariateFloatArray
            Mean of every cluster.
        """

    def loglikelihood(self, j: int, c: int) -> float:
        """Return the log-likelihood of cluster ``c`` under the component of family ``j``.

        Parameters
        ----------
        j : int
            Index of the family.
        c : int
            Index of the cluster.

        Returns
        -------
        float
            Finite value, or ``-inf`` for a pair that does not cover the cluster or is not estimated.
        """

    def failure(self, j: int, c: int) -> str | None:
        """Return why the log-likelihood of the pair is not finite, or ``None`` when it is finite.

        Parameters
        ----------
        j : int
            Index of the family.
        c : int
            Index of the cluster.

        Returns
        -------
        str or None
            Reason of the pair, or ``None``.
        """
