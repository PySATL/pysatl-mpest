"""Selector of the number of components as the number of local maxima of a Gaussian kernel density estimate."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import numpy.typing as npt

from ...kde import BandwidthSelector, gaussian_kde_density
from ...typings import UnivariateFloatArray
from ..component_count_selector import ComponentCountSelector
from ..exceptions import StructureSelectionError
from ..results import ComponentCountResult

_GRID_SIZE = 1024  # the number of points of the internal grid
_GRID_MARGIN = 3.0  # the margin of the grid beyond the extreme points of the sample, in bandwidths


class KDEPeaksCountSelector(ComponentCountSelector[ComponentCountResult]):
    """Selector of the number of components as the number of local maxima of a Gaussian kernel density estimate.

    The estimate is evaluated by :func:`~pysatl_mpest.kde.gaussian_kde_density` on an internal grid over the range of
    the sample; peaks are not filtered by height. The selector does not use the generator.

    :meth:`select` raises :class:`~.StructureSelectionError` if the estimate has more peaks than ``max_components``
    or no peak on the grid; errors of the bandwidth rule pass through unchanged.

    Parameters
    ----------
    bandwidth : float | BandwidthSelector
        Positive bandwidth, or a rule that chooses it by the sample of each call.
    max_components : int | numpy.integer
        The positive upper bound of the number of components.

    Attributes
    ----------
    bandwidth : float | BandwidthSelector
        The bandwidth as ``float``, or the same rule object.
    max_components : int
        The positive upper bound of the number of components.

    Raises
    ------
    TypeError
        If ``bandwidth`` is neither a number nor a :class:`~pysatl_mpest.kde.BandwidthSelector`.
    ValueError
        If ``bandwidth`` is not a positive finite number or ``max_components`` is not a positive integer.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    bandwidth: float | BandwidthSelector

    def __init__(self, bandwidth: float | BandwidthSelector, max_components: int | np.integer) -> None:
        super().__init__(max_components)
        self.bandwidth = _check_bandwidth(bandwidth)

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
        """Return the number of local maxima of the estimate on the grid for the checked sample."""

        bandwidth = self.bandwidth
        h = bandwidth if isinstance(bandwidth, float) else bandwidth.select(X)
        grid = np.linspace(X.min() - _GRID_MARGIN * h, X.max() + _GRID_MARGIN * h, _GRID_SIZE)
        density = gaussian_kde_density(X, h, grid)

        k = _count_peaks(density)
        if k == 0:
            raise StructureSelectionError(
                f"The kernel density estimate with the bandwidth {h} has no local maximum on the grid of "
                f"{_GRID_SIZE} points."
            )
        if k > self.max_components:
            raise StructureSelectionError(
                f"The kernel density estimate has {k} peaks, more than max_components = {self.max_components}."
            )
        return ComponentCountResult(k=k, mixture=None)


def _check_bandwidth(value: object) -> float | BandwidthSelector:
    """Return a rule as is, and a number as a positive finite ``float``."""

    if isinstance(value, BandwidthSelector):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"bandwidth must be a number or a BandwidthSelector, got {type(value).__name__}.")
    number = float(value)
    if not (np.isfinite(number) and number > 0):
        raise ValueError(f"bandwidth must be a positive finite number, got {value}.")
    return number


def _count_peaks(density: npt.NDArray[np.float64]) -> int:
    """Count the local maxima of the values; a run of equal values counts as one point."""

    # A plateau between a rise and a fall is one peak: a sample of one point gives two equal middle points of a
    # symmetric grid at its top, and a rule "strictly greater than both neighbours" would count no peak there.
    # A plateau between a fall and a rise (zero density between distant points) is not a peak.
    steps = np.sign(np.diff(density))
    steps = steps[steps != 0]
    return int(np.count_nonzero((steps[:-1] > 0) & (steps[1:] < 0)))
