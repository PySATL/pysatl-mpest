"""Gaussian kernel density estimate of a univariate sample on a grid of points."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike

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

    sample = _finite_1d(X, "X")
    if len(sample) == 0:
        raise ValueError("X must not be empty.")
    points = _finite_1d(grid, "grid")
    if not (np.isfinite(bandwidth) and bandwidth > 0):
        raise ValueError(f"bandwidth must be a positive finite number, got {bandwidth}.")

    n = len(sample)
    result = np.empty(points.shape, dtype=np.float64)
    rows = max(1, _BLOCK_SIZE // n)
    for start in range(0, len(points), rows):
        block = points[start : start + rows]
        scaled = (block[:, np.newaxis] - sample[np.newaxis, :]) / bandwidth
        result[start : start + rows] = np.exp(-0.5 * scaled**2).sum(axis=1)
    result /= n * bandwidth * np.sqrt(2.0 * np.pi)
    return result


def _finite_1d(values: ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Return a read-only one-dimensional finite ``float64`` copy of the values."""

    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got an array of shape {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array
