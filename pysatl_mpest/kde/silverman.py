"""Silverman's rule of thumb for the bandwidth of a Gaussian kernel density estimate."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import numpy.typing as npt

from .bandwidth_selector import BandwidthSelector


class SilvermanSelector(BandwidthSelector):
    r"""Silverman's rule of thumb for the bandwidth (Silverman, 1986).

    If one of the two scales of the formula is zero, the other one is used; :meth:`select` raises
    :class:`ValueError` if all values of the sample are equal.

    Notes
    -----
    .. math::

        h = 0.9 \min\left(\hat\sigma, \frac{\mathrm{IQR}}{1.34}\right) n^{-1/5},

    where :math:`\hat\sigma` is the sample standard deviation with the denominator :math:`n - 1`,
    :math:`\mathrm{IQR}` is the interquartile range with linearly interpolated quartiles and :math:`n` is the
    size of the sample.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    def _select(self, X: npt.NDArray[np.float64]) -> float:
        """Return the rule-of-thumb bandwidth of the checked sample."""

        _require_spread(X)
        sigma = float(np.std(X, ddof=1))
        q75, q25 = np.percentile(X, [75, 25])
        iqr_scale = float(q75 - q25) / 1.34
        scale = _positive_min(sigma, iqr_scale)
        return float(0.9 * scale * len(X) ** (-0.2))


def _require_spread(X: npt.NDArray[np.float64]) -> None:
    """Raise ``ValueError`` if all values of the checked sample are equal."""

    if X.min() == X.max():
        raise ValueError("X has no spread: all its values are equal.")


def _positive_min(first: float, second: float) -> float:
    """Return the smaller scale if it is positive, otherwise the larger one."""

    # As R ``bw.nrd0``: if one scale is zero, the positive one is used.
    smaller = min(first, second)
    return smaller if smaller > 0 else max(first, second)
