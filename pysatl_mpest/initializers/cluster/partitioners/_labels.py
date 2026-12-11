"""Conversion of cluster labels to a partition matrix."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
from numpy.typing import ArrayLike

from ....typings import MultivariateFloatArray


def one_hot(labels: ArrayLike, k: int) -> MultivariateFloatArray:
    """Turn cluster labels into a partition matrix of shape ``(n, k)``."""

    return np.asarray(np.asarray(labels)[:, np.newaxis] == np.arange(k), dtype=np.float64)
