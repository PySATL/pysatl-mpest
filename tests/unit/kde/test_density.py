"""Unit tests of the Gaussian kernel density estimate ``gaussian_kde_density``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import pytest
from pysatl_mpest.kde import density, gaussian_kde_density
from scipy.stats import gaussian_kde, norm


def _bimodal_sample() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(5.0, 0.5, 50)])


@pytest.mark.parametrize("bandwidth", [0.1, 1.5], ids=["narrow", "wide"])
def test_matches_scipy_gaussian_kde_with_same_bandwidth(bandwidth: float) -> None:
    X = _bimodal_sample()
    grid = np.linspace(X.min() - 3 * bandwidth, X.max() + 3 * bandwidth, 301)

    result = gaussian_kde_density(X, bandwidth, grid)
    reference = gaussian_kde(X, bw_method=bandwidth / X.std(ddof=1))(grid)

    assert result.dtype == np.float64
    assert result.shape == (301,)
    np.testing.assert_allclose(result, reference, rtol=1e-12)


def test_integrates_to_one_on_wide_grid() -> None:
    X = _bimodal_sample()
    bandwidth = 0.4
    grid = np.linspace(X.min() - 10 * bandwidth, X.max() + 10 * bandwidth, 4001)

    result = gaussian_kde_density(X, bandwidth, grid)

    assert np.trapezoid(result, grid) == pytest.approx(1.0, abs=1e-9)


def test_single_point_sample_is_normal_density() -> None:
    grid = [4.0, -1.0, 1.5, 2.0]

    result = gaussian_kde_density([1.5], 0.5, grid)

    np.testing.assert_allclose(result, norm.pdf(grid, loc=1.5, scale=0.5), rtol=1e-14)


# The grids differ in length, so that a block left unwritten cannot hold the values of the other case.
@pytest.mark.parametrize(
    ("block_size", "grid_size"),
    [
        pytest.param(2, 9, id="smaller-than-sample"),
        pytest.param(12, 11, id="partial-last-block"),
    ],
)
def test_blocked_evaluation_matches_scipy(monkeypatch: pytest.MonkeyPatch, block_size: int, grid_size: int) -> None:
    X = np.array([-1.0, 0.0, 0.5, 2.0, 3.5])
    grid = np.linspace(-2.0, 5.0, grid_size)
    monkeypatch.setattr(density, "_BLOCK_SIZE", block_size)

    result = gaussian_kde_density(X, 0.7, grid)

    reference = gaussian_kde(X, bw_method=0.7 / X.std(ddof=1))(grid)
    np.testing.assert_allclose(result, reference, rtol=1e-12)


@pytest.mark.parametrize(
    ("sample", "match"),
    [
        pytest.param([[1.0], [2.0]], r"^X must be one-dimensional, got an array of shape \(2, 1\)", id="column"),
        pytest.param([], r"^X must not be empty", id="empty"),
        pytest.param([1.0, np.nan], r"^X must contain only finite values", id="nan"),
        pytest.param([1.0, np.inf], r"^X must contain only finite values", id="positive-infinity"),
    ],
)
def test_rejects_invalid_sample(sample: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gaussian_kde_density(sample, 1.0, [0.0])


@pytest.mark.parametrize(
    ("grid", "match"),
    [
        pytest.param([[0.0], [1.0]], r"^grid must be one-dimensional", id="column"),
        pytest.param([0.0, np.nan], r"^grid must contain only finite values", id="nan"),
        pytest.param([0.0, np.inf], r"^grid must contain only finite values", id="positive-infinity"),
    ],
)
def test_rejects_invalid_grid(grid: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gaussian_kde_density([1.0, 2.0], 1.0, grid)


@pytest.mark.parametrize(
    "bandwidth",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(-1.0, id="negative"),
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="positive-infinity"),
    ],
)
def test_rejects_bandwidth_that_is_not_positive_and_finite(bandwidth: float) -> None:
    with pytest.raises(ValueError, match=r"^bandwidth must be a positive finite number, got "):
        gaussian_kde_density([1.0, 2.0], bandwidth, [0.0])
