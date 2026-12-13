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

# Every mode of a Gaussian kernel density estimate lies within one bandwidth of a point of the sample: farther from
# all points every term of the second derivative is positive. The grid therefore covers only the pieces around the
# groups of points, with a margin of two bandwidths, so that each mode is inside a piece and not at its end.
_PIECE_MARGIN = 2.0  # the margin of a piece of the grid beyond the points of its group, in bandwidths
_NODES_PER_BANDWIDTH = 16  # the step of the grid is at most the bandwidth divided by this number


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
        density = gaussian_kde_density(X, h, _grid_near_sample(X, h))

        k = _count_peaks(density)
        if k == 0:
            raise StructureSelectionError(
                f"The kernel density estimate has no local maximum on the grid: the bandwidth {h} is below the "
                f"resolution of the values of the sample."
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


def _grid_near_sample(X: UnivariateFloatArray, h: float) -> npt.NDArray[np.float64]:
    """Return the nodes of the pieces of the grid around the groups of points of the sample, in increasing order."""

    # The estimate is strictly convex between the pieces and on their margins, so the nodes of all pieces form one
    # sequence: a peak can neither appear nor vanish at a joint.
    points = np.sort(X)
    margin = _PIECE_MARGIN * h
    with np.errstate(over="ignore", invalid="ignore"):
        cuts = np.flatnonzero(np.diff(points) > 2 * margin)
        starts = np.concatenate(([points[0]], points[cuts + 1])) - margin
        ends = np.concatenate((points[cuts], [points[-1]])) + margin
        counts = np.ceil((ends - starts) / h * _NODES_PER_BANDWIDTH) + 1
    if not np.isfinite(counts).all():  # an infinite end of a piece gives an infinite or undefined count
        raise ValueError(f"The grid around the sample with the margin {margin} is not finite.")
    return np.concatenate([np.linspace(a, b, int(m)) for a, b, m in zip(starts, ends, counts, strict=True)])


def _count_peaks(density: npt.NDArray[np.float64]) -> int:
    """Count the local maxima of the values; a run of equal values counts as one point."""

    # A plateau between a rise and a fall is one peak: a sample of one point gives two equal middle points of a
    # symmetric grid at its top, and a rule "strictly greater than both neighbours" would count no peak there.
    # A plateau between a fall and a rise (zero density between distant points) is not a peak.
    steps = np.sign(np.diff(density))
    steps = steps[steps != 0]
    return int(np.count_nonzero((steps[:-1] > 0) & (steps[1:] < 0)))
