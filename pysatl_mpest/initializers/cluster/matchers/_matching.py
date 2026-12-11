"""Pure functions that solve the assignment of clusters to families and order identical families."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
from scipy.optimize import linear_sum_assignment

from ....typings import MultivariateFloatArray, UnivariateFloatArray, UnivariateIntArray


def solve_assignment(cost: MultivariateFloatArray) -> UnivariateIntArray | None:
    """Return the column of each row in the minimal-cost assignment, or ``None`` if every assignment is forbidden.

    A cost of ``+inf`` forbids a pair; the pair is chosen only when no assignment avoids it.

    Parameters
    ----------
    cost : MultivariateFloatArray
        Square ``k x k`` matrix of costs.

    Returns
    -------
    UnivariateIntArray or None
        Column assigned to each row, or ``None`` if no feasible assignment exists.

    Raises
    ------
    ValueError
        If ``cost`` is not a square matrix or contains ``NaN`` or ``-inf``.
    """

    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:  # noqa: PLR2004
        raise ValueError(f"The cost matrix must be square, got an array of shape {cost.shape}.")

    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("The cost matrix must not contain NaN or -inf.")

    try:
        _, columns = linear_sum_assignment(cost)
    except ValueError:
        return None

    return columns


def order_identical(
    assignment: UnivariateIntArray,
    groups: tuple[tuple[int, ...], ...],
    means: UnivariateFloatArray,
) -> UnivariateIntArray:
    """Redistribute the clusters inside every group of identical families by increasing mean.

    Parameters
    ----------
    assignment : UnivariateIntArray
        Permutation where ``assignment[j]`` is the cluster assigned to family ``j``.
    groups : tuple of tuple of int
        Groups of identical family indices.
    means : UnivariateFloatArray
        ``means[c]`` is the mean of cluster ``c``.

    Returns
    -------
    UnivariateIntArray
        New array of the same length; ``assignment`` is not modified.
    """

    result = assignment.copy()

    for members in groups:
        clusters = sorted((assignment[member] for member in members), key=lambda c: (means[c], c))
        for member, cluster in zip(members, clusters):
            result[member] = cluster

    return result
