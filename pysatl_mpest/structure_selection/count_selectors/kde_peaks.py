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
_KERNEL_CUTOFF = 39.0  # exp(-0.5 * 39**2) is exactly 0.0 in float64: farther points add nothing to the estimate
_BLOCK_NODES = 256  # the number of nodes of the grid that share one window of points of the sample
_NOISE = 1e-12  # relative differences below this are rounding noise: a sum of kernels is exact to about 1e-16


class KDEPeaksCountSelector(ComponentCountSelector[ComponentCountResult]):
    """Selector of the number of components as the number of local maxima of a Gaussian kernel density estimate.

    The estimate is evaluated by :func:`~pysatl_mpest.kde.gaussian_kde_density` on an internal grid near the points of
    the sample; peaks are not filtered by height. The selector does not use the generator.

    :meth:`select` raises :class:`~.StructureSelectionError` if the estimate has more peaks than ``max_components``
    or no peak, which happens only when the bandwidth is below the resolution of the values of the sample; errors of the
    bandwidth rule pass through unchanged.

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
        points = np.sort(X)
        density = _density_near_sample(points, h, _grid_near_sample(points, h))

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


def _grid_near_sample(points: npt.NDArray[np.float64], h: float) -> npt.NDArray[np.float64]:
    """Return the nodes of the pieces of the grid around the groups of the sorted points, in increasing order."""

    # The estimate is strictly convex between the pieces and on their margins, so the nodes of all pieces form one
    # sequence: a peak can neither appear nor vanish at a joint.
    margin = _PIECE_MARGIN * h
    with np.errstate(over="ignore", invalid="ignore"):
        cuts = np.flatnonzero(np.diff(points) > 2 * margin)
        starts = np.concatenate(([points[0]], points[cuts + 1])) - margin
        ends = np.concatenate((points[cuts], [points[-1]])) + margin
        counts = np.ceil((ends - starts) / h * _NODES_PER_BANDWIDTH) + 1
    if not np.isfinite(counts).all():  # an infinite end of a piece gives an infinite or undefined count
        raise ValueError(f"The grid around the sample with the margin {margin} is not finite.")

    sizes = counts.astype(np.int64)
    piece = np.repeat(np.arange(len(sizes)), sizes)
    index = np.arange(len(piece)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    steps = np.divide(ends - starts, sizes - 1, out=np.zeros_like(starts), where=sizes > 1)
    nodes = starts[piece] + index * steps[piece]
    last = np.cumsum(sizes) - 1
    nodes[last] = ends
    return nodes


def _density_near_sample(
    points: npt.NDArray[np.float64], h: float, grid: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the estimate at the increasing nodes, summing for each block of nodes only the points near it."""

    density = np.empty_like(grid)
    n = len(points)
    window = _KERNEL_CUTOFF * h
    for start in range(0, len(grid), _BLOCK_NODES):
        block = grid[start : start + _BLOCK_NODES]
        lo = np.searchsorted(points, block[0] - window, side="left")
        hi = np.searchsorted(points, block[-1] + window, side="right")
        # Every node lies within the margin of a piece from a point, so the window is never empty.
        density[start : start + _BLOCK_NODES] = gaussian_kde_density(points[lo:hi], h, block) * ((hi - lo) / n)
    return density


def _count_peaks(density: npt.NDArray[np.float64]) -> int:
    """Count the local maxima of the values; a run of values equal up to the rounding noise counts as one point."""

    # A plateau between a rise and a fall is one peak: a sample of one point gives two equal middle points of a
    # symmetric grid at its top, and a rule "strictly greater than both neighbours" would count no peak there.
    # A plateau between a fall and a rise (zero density between distant points) is not a peak.
    # On a flat top, as on a sample on a lattice, the differences are rounding noise with random signs.
    differences = np.diff(density)
    differences[np.abs(differences) < _NOISE * np.maximum(density[:-1], density[1:])] = 0.0
    steps = np.sign(differences)
    steps = steps[steps != 0]
    return int(np.count_nonzero((steps[:-1] > 0) & (steps[1:] < 0)))
