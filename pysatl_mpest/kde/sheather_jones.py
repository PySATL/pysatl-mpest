"""Sheather-Jones rule of the bandwidth of a Gaussian kernel density estimate."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from .bandwidth_selector import BandwidthSelector
from .silverman import _positive_min, _require_spread

_N_BINS = 1000  # bins of the grouped sample, as ``nb`` of R ``bw.SJ``
_DELTA_MAX = 1000.0  # squared scaled distances from this value on add nothing, as ``DELMAX`` of R
_MAX_EXPANSIONS = 99  # expansions of the search interval before the rule gives up, as in R ``bw.SJ``


class SheatherJonesSelector(BandwidthSelector):
    r"""Sheather-Jones plug-in bandwidth (Sheather and Jones, 1991), as R ``bw.SJ(x, method = "ste")``.

    The sample is grouped into 1000 bins as in R. The root of the equation is found to the precision of floating
    point, so the bandwidth equals that of R with ``tol = 1e-14``; the default tolerance of R moves its value by up to
    about one percent. If one of the two scales of the pilot bandwidths is zero, the other one is used, where R fails;
    :meth:`select` raises :class:`ValueError` if all values of the sample are equal or if no root is found.

    Notes
    -----
    The bandwidth :math:`h` solves

    .. math::

        h = \left(\frac{1}{2 \sqrt{\pi} \, n \, \hat\psi_4\big(g(h)\big)}\right)^{1/5},
        \qquad
        g(h) = 1.357 \left(\frac{\hat\psi_4(a)}{-\hat\psi_6(b)}\right)^{1/7} h^{5/7},

    where :math:`\hat\psi_4` and :math:`\hat\psi_6` are the kernel estimates of :math:`\int (f'')^2` and
    :math:`-\int (f''')^2` on the grouped sample, :math:`a = 1.24 \, s \, n^{-1/7}`, :math:`b = 1.23 \, s \, n^{-1/9}`
    and :math:`s = \min(\hat\sigma, \mathrm{IQR} / 1.349)`, or the positive one of them if the other is zero.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    def _select(self, X: npt.NDArray[np.float64]) -> float:
        """Return the Sheather-Jones bandwidth of the checked sample."""

        _require_spread(X)
        with np.errstate(all="ignore"):
            n = len(X)
            q75, q25 = np.percentile(X, [75, 25])
            scale = _positive_min(float(np.std(X, ddof=1)), float(q75 - q25) / 1.349)
            bin_width, counts = _pair_counts(X, _N_BINS)
            a = 1.24 * scale * n ** (-1 / 7)
            b = 1.23 * scale * n ** (-1 / 9)
            c1 = 1 / (2 * np.sqrt(np.pi) * n)
            td = -_phi6(n, bin_width, counts, b)
            alpha2 = 1.357 * (_phi4(n, bin_width, counts, a) / td) ** (1 / 7)

            def equation(h: float) -> float:
                return (c1 / _phi4(n, bin_width, counts, alpha2 * h ** (5 / 7))) ** (1 / 5) - h

            h_max = 1.144 * scale * n ** (-1 / 5)
            lower, upper = 0.1 * h_max, h_max
            f_lower, f_upper = equation(lower), equation(upper)
            expansions = 0
            # As in R, the interval is widened until the signs differ; a NaN value gives no sign change.
            while not f_lower * f_upper <= 0:
                if expansions == _MAX_EXPANSIONS:
                    raise ValueError(
                        f"The Sheather-Jones equation has no root in the search interval after {_MAX_EXPANSIONS} "
                        "expansions."
                    )
                if expansions % 2 == 0:
                    upper *= 1.2
                    f_upper = equation(upper)
                else:
                    lower /= 1.2
                    f_lower = equation(lower)
                expansions += 1
            return float(brentq(equation, lower, upper, xtol=1e-12 * h_max))


def _pair_counts(X: npt.NDArray[np.float64], n_bins: int) -> tuple[float, npt.NDArray[np.float64]]:
    """Return the bin width and the numbers of pairs of sample points by the distance between their bins."""

    bin_width = (X.max() - X.min()) * 1.01 / n_bins
    # Truncation towards zero, as ``(int)`` in C and R: the bin around zero is twice as wide, as in R.
    bins = np.trunc(X / bin_width).astype(np.int64)
    bins -= bins.min()
    weights = np.bincount(bins, minlength=n_bins)
    counts = np.correlate(weights, weights, mode="full")[n_bins - 1 :].astype(np.float64)
    counts[0] = np.sum(weights * (weights - 1)) / 2
    return float(bin_width), counts


def _phi4(n: int, bin_width: float, counts: npt.NDArray[np.float64], h: float) -> np.float64:
    """Return the kernel estimate of the integral of the squared second derivative of the density."""

    delta = (np.arange(len(counts)) * bin_width / h) ** 2
    kept = delta < _DELTA_MAX
    delta = delta[kept]
    total = 2 * np.sum(np.exp(-delta / 2) * (delta**2 - 6 * delta + 3) * counts[kept]) + 3 * n
    # A power of a Python float raises OverflowError; a numpy power gives infinity.
    return np.float64(total / (n * (n - 1) * np.float64(h) ** 5 * np.sqrt(2 * np.pi)))


def _phi6(n: int, bin_width: float, counts: npt.NDArray[np.float64], h: float) -> np.float64:
    """Return the kernel estimate of minus the integral of the squared third derivative of the density."""

    delta = (np.arange(len(counts)) * bin_width / h) ** 2
    kept = delta < _DELTA_MAX
    delta = delta[kept]
    total = 2 * np.sum(np.exp(-delta / 2) * (delta**3 - 15 * delta**2 + 45 * delta - 15) * counts[kept]) - 15 * n
    return np.float64(total / (n * (n - 1) * np.float64(h) ** 7 * np.sqrt(2 * np.pi)))
