"""Unit tests of the selector ``KDEPeaksCountSelector`` of the number of components by kernel density peaks."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import warnings

import numpy as np
import pytest
from pysatl_mpest.kde import BandwidthSelector, gaussian_kde_density
from pysatl_mpest.structure_selection import ComponentCountResult, KDEPeaksCountSelector, StructureSelectionError
from pysatl_mpest.structure_selection.count_selectors.kde_peaks import _density_near_sample, _grid_near_sample


class RecordingBandwidthSelector(BandwidthSelector):
    """Rule that records the samples it gets and returns a given bandwidth or raises a given exception."""

    def __init__(self, bandwidth: float = 1.0, error: Exception | None = None) -> None:
        self._bandwidth = bandwidth
        self._error = error
        self.samples: list[np.ndarray] = []

    def _select(self, X: np.ndarray) -> float:
        self.samples.append(X)
        if self._error is not None:
            raise self._error
        return self._bandwidth


class TestCreation:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(1, 1.0, id="int"),
            pytest.param(np.float64(0.5), 0.5, id="numpy-float"),
            pytest.param(np.int64(2), 2.0, id="numpy-integer"),
        ],
    )
    def test_stores_bandwidth_as_float(self, value: float, expected: float) -> None:
        selector = KDEPeaksCountSelector(value, 3)

        assert selector.bandwidth == expected
        assert type(selector.bandwidth) is float

    def test_stores_rule_object_itself(self) -> None:
        rule = RecordingBandwidthSelector()

        selector = KDEPeaksCountSelector(rule, 3)

        assert selector.bandwidth is rule

    def test_stores_max_components(self) -> None:
        max_components = 3

        assert KDEPeaksCountSelector(1.0, max_components).max_components == max_components

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1.0, id="negative"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
        ],
    )
    def test_rejects_bandwidth_that_is_not_positive_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match="bandwidth must be a positive finite number"):
            KDEPeaksCountSelector(value, 3)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("1", id="string"),
            pytest.param(None, id="none"),
            pytest.param(True, id="bool"),
        ],
    )
    def test_rejects_bandwidth_that_is_neither_number_nor_rule(self, value: object) -> None:
        with pytest.raises(
            TypeError, match=rf"^bandwidth must be a number or a BandwidthSelector, got {type(value).__name__}\."
        ):
            KDEPeaksCountSelector(value, 3)  # type: ignore[arg-type]


class TestBandwidth:
    @pytest.mark.parametrize(
        ("bandwidth", "expected_k"),
        [
            pytest.param(1.0, 2, id="narrow-two-peaks"),
            pytest.param(10.0, 1, id="wide-one-peak"),
        ],
    )
    def test_uses_number_as_is(self, bandwidth: float, expected_k: int) -> None:
        X = np.array([0.0, 10.0])

        assert KDEPeaksCountSelector(bandwidth, 3).select(X).k == expected_k

    def test_asks_rule_once_for_checked_sample(self) -> None:
        rule = RecordingBandwidthSelector(bandwidth=1.0)
        X = np.array([0.0, 10.0])

        KDEPeaksCountSelector(rule, 3).select(X)

        assert len(rule.samples) == 1
        np.testing.assert_array_equal(rule.samples[0], X)

    @pytest.mark.parametrize(
        ("bandwidth", "expected_k"),
        [
            pytest.param(1.0, 2, id="narrow-two-peaks"),
            pytest.param(10.0, 1, id="wide-one-peak"),
        ],
    )
    def test_rule_bandwidth_decides_the_count(self, bandwidth: float, expected_k: int) -> None:
        rule = RecordingBandwidthSelector(bandwidth=bandwidth)

        assert KDEPeaksCountSelector(rule, 3).select([0.0, 10.0]).k == expected_k

    def test_rule_error_passes_unchanged(self) -> None:
        error = ValueError("rule failure")
        selector = KDEPeaksCountSelector(RecordingBandwidthSelector(error=error), 3)

        with pytest.raises(ValueError) as info:
            selector.select([0.0, 10.0])

        assert info.value is error


class TestPeaks:
    @pytest.mark.parametrize(
        "sample",
        [
            pytest.param([5.0], id="one-point"),
            pytest.param([5.0, 5.0, 5.0], id="equal-points"),
        ],
    )
    def test_plateau_of_equal_grid_points_is_one_peak(self, sample: list[float]) -> None:
        assert KDEPeaksCountSelector(1.0, 3).select(sample).k == 1

    def test_zero_density_between_distant_points_is_not_a_peak(self) -> None:
        expected_k = 2

        assert KDEPeaksCountSelector(0.5, 3).select([0.0, 100.0]).k == expected_k

    def test_returns_component_count_result_without_mixture(self) -> None:
        result = KDEPeaksCountSelector(0.5, 3).select([0.0, 100.0])

        assert isinstance(result, ComponentCountResult)
        assert result.mixture is None

    def test_accepts_peak_count_equal_to_max_components(self) -> None:
        expected_k = 3

        assert KDEPeaksCountSelector(0.5, 3).select([0.0, 100.0, 200.0]).k == expected_k

    def test_rejects_more_peaks_than_max_components(self) -> None:
        with pytest.raises(StructureSelectionError, match="3 peaks, more than max_components = 2"):
            KDEPeaksCountSelector(0.5, 2).select([0.0, 100.0, 200.0])

    @pytest.mark.parametrize(
        ("sample", "bandwidth"),
        [
            pytest.param(np.linspace(0.0, 1.0, 1001), 0.0465, id="linspace"),
            pytest.param(np.repeat(np.arange(50.0), 20), 2.301, id="repeated-integers"),
            pytest.param(np.linspace(0.0, 1e-3, 1001), 4.65e-5, id="density-far-above-one"),
        ],
    )
    def test_rounding_noise_on_flat_top_is_one_peak(self, sample: np.ndarray, bandwidth: float) -> None:
        assert KDEPeaksCountSelector(bandwidth, 3).select(sample).k == 1

    def test_flat_shelf_on_a_slope_is_not_a_peak(self) -> None:
        # A dense lattice next to a sparse one: the estimate falls from one flat level to a lower one and falls again.
        sample = np.concatenate([np.linspace(0.0, 1.0, 2001), np.linspace(1.001, 2.0, 1000)])

        assert KDEPeaksCountSelector(0.0465, 3).select(sample).k == 1

    def test_far_point_does_not_hide_peaks(self) -> None:
        expected_k = 3

        assert KDEPeaksCountSelector(0.1, 5).select([0.0, 0.5, 1000.0]).k == expected_k

    def test_resolves_modes_closer_than_an_eighth_of_bandwidth(self) -> None:
        # The two modes lie at about +-0.11 bandwidths; a step of an eighth of the bandwidth sees one peak.
        expected_k = 2

        assert KDEPeaksCountSelector(1.0, 3).select([-1.002, 1.002]).k == expected_k

    def test_rejects_bandwidth_below_resolution_of_values(self) -> None:
        with pytest.raises(StructureSelectionError, match="below the resolution"):
            KDEPeaksCountSelector(1e-20, 3).select([1.0, 2.0])

    def test_rejects_grid_that_overflows(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the overflow is reported by the error, not by warnings of numpy
            with pytest.raises(ValueError, match="not finite"):
                KDEPeaksCountSelector(1e308, 3).select([-1e308, 1e308])

    def test_does_not_advance_generator(self) -> None:
        rng = np.random.default_rng(7)
        state = rng.bit_generator.state

        KDEPeaksCountSelector(0.5, 3).select([0.0, 100.0], random_state=rng)

        assert rng.bit_generator.state == state


def _two_components_and_far_point() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 1.0, 500), rng.normal(5.0, 1.0, 500), [1000.0]])


def _two_distant_clusters() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 1.0, 50), rng.normal(200.0, 1.0, 50)])


class TestDensity:
    @pytest.mark.parametrize(
        ("sample", "bandwidth"),
        [
            pytest.param(_two_components_and_far_point(), 0.04, id="far-point"),
            pytest.param(np.arange(2000) / 7, 0.05, id="lattice"),
            pytest.param(_two_distant_clusters(), 0.3, id="distant-clusters"),
            pytest.param(np.random.default_rng(42).normal(0.0, 100.0, 200), 10.0, id="bandwidth-above-one"),
            # 257 nodes: the last block of nodes has one node.
            pytest.param(np.array([0.0, 3.0, 6.0, 9.0, 12.0]), 1.0, id="last-block-of-one-node"),
        ],
    )
    def test_equals_full_sum_up_to_rounding(self, sample: np.ndarray, bandwidth: float) -> None:
        points = np.sort(sample)
        grid = _grid_near_sample(points, bandwidth)

        np.testing.assert_allclose(
            _density_near_sample(points, bandwidth, grid),
            gaussian_kde_density(points, bandwidth, grid),
            rtol=1e-12,
            atol=0.0,
        )

    def test_grid_nodes_follow_pieces(self) -> None:
        bandwidth = 0.1
        grid = _grid_near_sample(np.array([0.0, 0.5, 1000.0]), bandwidth)
        steps = np.diff(grid)

        assert np.all(steps > 0)
        assert grid[0] == pytest.approx(-0.2)
        assert grid[-1] == pytest.approx(1000.2)
        assert steps[steps < bandwidth / 2].max() <= bandwidth / 16 * (1 + 1e-9)
        assert not np.any((grid > 0.7 + 1e-9) & (grid < 999.8 - 1e-9))
