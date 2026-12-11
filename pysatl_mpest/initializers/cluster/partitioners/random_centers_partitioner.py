"""Partitioning by random centers drawn from the sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np

from ....typings import MultivariateFloatArray, UnivariateFloatArray
from ._labels import one_hot
from .base import Partitioner


class RandomCentersPartitioner(Partitioner):
    """Assign every point to the nearest of ``k`` centers drawn from the distinct values of the sample.

    The centers are drawn without replacement and are not refined. Each point goes to the nearest center by absolute
    distance; ties go to the center with the smaller column number. Every center is a point of the sample in its own
    cluster, so no cluster is empty.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        partition
    """

    def partition(self, X: UnivariateFloatArray, k: int, rng: np.random.Generator) -> MultivariateFloatArray:
        """Divide the sample between randomly drawn centers.

        Parameters
        ----------
        X : UnivariateFloatArray
            One-dimensional sample of finite values; the caller ensures that it has at least ``k`` distinct values.
        k : int
        rng : numpy.random.Generator
            Generator from which the centers are drawn.

        Returns
        -------
        MultivariateFloatArray
            Partition matrix of shape ``(n, k)``; column ``j`` is the cluster of the ``j``-th drawn center.
        """

        # Centers are not refined, so every draw gives a different cheap partition for a multistart.
        centers = rng.choice(np.unique(X), size=k, replace=False)
        labels = np.abs(X[:, np.newaxis] - centers).argmin(axis=1)

        return one_hot(labels, k)
