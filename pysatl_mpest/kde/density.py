"""Gaussian kernel density estimate of a univariate sample on a grid of points."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike

from .._validation import check_finite_1d, check_positive_finite

_BLOCK_SIZE = 2**20  # the largest number of elements of a block of kernel values held in memory at once


def gaussian_kde_density(X: ArrayLike, bandwidth: float, grid: ArrayLike) -> npt.NDArray[np.float64]:
    r"""Return the Gaussian kernel density estimate of a sample at the points of a grid.

    Parameters
    ----------
    X : ArrayLike
        One-dimensional non-empty sample.
    bandwidth : float
        Positive bandwidth :math:`h`, see :class:`~pysatl_mpest.kde.BandwidthSelector` to choose it by a rule.
    grid : ArrayLike
        One-dimensional points at which the density is evaluated.

    Returns
    -------
    NDArray[np.float64]
        The values of the estimate at the points of ``grid``, in the same order.

    Raises
    ------
    ValueError
        If ``X`` or ``grid`` is not one-dimensional or contains values that are not finite, if ``X`` is empty, or if
        ``bandwidth`` is not a positive finite number.

    Notes
    -----
    .. math::

        \hat f_h(x) = \frac{1}{n h} \sum_{i=1}^{n} \varphi\left(\frac{x - X_i}{h}\right),

    where :math:`\varphi` is the standard normal density.
    """

    sample = check_finite_1d(X, "X")
    if len(sample) == 0:
        raise ValueError("X must not be empty.")
    points = check_finite_1d(grid, "grid")
    check_positive_finite(bandwidth, "bandwidth")

    n = len(sample)
    result = np.empty(points.shape, dtype=np.float64)
    rows = max(1, _BLOCK_SIZE // n)
    for start in range(0, len(points), rows):
        block = points[start : start + rows]
        scaled = (block[:, np.newaxis] - sample[np.newaxis, :]) / bandwidth
        result[start : start + rows] = np.exp(-0.5 * scaled**2).sum(axis=1)
    result /= n * bandwidth * np.sqrt(2.0 * np.pi)
    return result
