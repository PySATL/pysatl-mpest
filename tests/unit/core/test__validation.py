"""Unit tests for ``sample_coverage`` and ``zero_weight_components`` with mock components."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_mpest.core._validation import sample_coverage, zero_weight_components
from pysatl_mpest.core.mixture import MixtureModel

from tests.mocks.distributions import MockContinuousDistribution, ScriptedLpdfDistribution


def mixture_of(*lpdf_columns: ArrayLike, log_weights: ArrayLike | None = None) -> MixtureModel:
    """A mixture whose components return the given log-densities, one column per component."""

    components = [cast(ParametricFamilyDistribution, ScriptedLpdfDistribution(column)) for column in lpdf_columns]
    mixture = MixtureModel(components)

    return mixture if log_weights is None else mixture.with_log_weights(log_weights)


def mock_mixture_of(n_components: int, weights: ArrayLike | None = None) -> MixtureModel:
    """A mixture of mock components with the given weights; component densities do not matter."""

    components = [cast(ParametricFamilyDistribution, MockContinuousDistribution()) for _ in range(n_components)]
    return MixtureModel(components, weights=weights)


def test_reports_nothing_when_log_density_is_finite_everywhere() -> None:
    mixture = mixture_of([-1.0, -2.0, -3.0], [-1.5, -0.5, -4.0])

    coverage = sample_coverage(mixture, np.array([10.0, 20.0, 30.0]))

    np.testing.assert_array_equal(coverage.uncovered, [])
    np.testing.assert_array_equal(coverage.undefined, [])


def test_reports_point_uncovered_only_when_no_component_covers_it() -> None:
    mixture = mixture_of(
        [-np.inf, -np.inf, -1.0, -np.inf],
        [-np.inf, -2.0, -np.inf, -np.inf],
    )

    coverage = sample_coverage(mixture, np.array([10.0, 20.0, 30.0, 40.0]))

    np.testing.assert_array_equal(coverage.uncovered, [0, 3])
    np.testing.assert_array_equal(coverage.undefined, [])


def test_reports_nan_point_as_undefined_not_uncovered() -> None:
    mixture = mixture_of(
        [np.nan, -1.0, -np.inf, np.nan],
        [-1.0, -1.0, -np.inf, -np.inf],
    )

    coverage = sample_coverage(mixture, np.array([10.0, 20.0, 30.0, 40.0]))

    np.testing.assert_array_equal(coverage.undefined, [0, 3])
    np.testing.assert_array_equal(coverage.uncovered, [2])


def test_returns_one_dimensional_integer_indices() -> None:
    mixture = mixture_of(
        [-np.inf, -np.inf, -1.0, -np.inf],
        [-np.inf, -2.0, -np.inf, -np.inf],
    )

    coverage = sample_coverage(mixture, np.array([10.0, 20.0, 30.0, 40.0]))

    for indices in (coverage.uncovered, coverage.undefined):
        assert indices.ndim == 1
        assert indices.dtype.kind == "i"


def test_reports_nothing_for_empty_sample() -> None:
    mixture = mixture_of([], [])

    coverage = sample_coverage(mixture, np.array([]))

    assert coverage.uncovered.shape == (0,)
    assert coverage.undefined.shape == (0,)


def test_component_with_zero_weight_covers_nothing() -> None:
    mixture = mixture_of([-np.inf, -1.0], [-2.0, -np.inf], log_weights=[0.0, -np.inf])

    coverage = sample_coverage(mixture, np.array([10.0, 20.0]))

    np.testing.assert_array_equal(coverage.uncovered, [0])
    np.testing.assert_array_equal(coverage.undefined, [])


def test_reports_pos_inf_point_as_undefined() -> None:
    mixture = mixture_of([np.inf, -1.0], [-1.0, -1.0])

    coverage = sample_coverage(mixture, np.array([10.0, 20.0]))

    np.testing.assert_array_equal(coverage.undefined, [0])
    np.testing.assert_array_equal(coverage.uncovered, [])


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        pytest.param([1.0, 0.0], [1], id="last-of-two"),
        pytest.param([0.0, 1.0, 0.0], [0, 2], id="first-and-last-of-three-in-ascending-order"),
        pytest.param([0.5, 0.49999999, 0.0], [2], id="unnormalized-sum-below-one"),
    ],
)
def test_reports_zero_weight_passed_to_the_constructor(weights: list[float], expected: list[int]) -> None:
    mixture = mock_mixture_of(len(weights), weights=weights)

    zero_weight = zero_weight_components(mixture)

    np.testing.assert_array_equal(zero_weight, expected)


def test_reports_component_with_negative_infinite_log_weight() -> None:
    mixture = mock_mixture_of(2).with_log_weights([0.0, -np.inf])

    zero_weight = zero_weight_components(mixture)

    np.testing.assert_array_equal(zero_weight, [1])


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([0.3, 0.7], id="ordinary-positive"),
        pytest.param([1.0 - 1e-300, 1e-300], id="very-small-positive"),
    ],
)
def test_does_not_report_positive_weights(weights: list[float]) -> None:
    mixture = mock_mixture_of(len(weights), weights=weights)

    zero_weight = zero_weight_components(mixture)

    assert zero_weight.shape == (0,)


@pytest.mark.parametrize(
    ("log_weight", "expected"),
    [
        pytest.param(np.log(2.0 * np.finfo(np.float64).tiny), [1], id="at-the-threshold"),
        pytest.param(np.log(4.0 * np.finfo(np.float64).tiny), [], id="above-the-threshold"),
    ],
)
def test_reports_weight_at_the_inclusive_threshold_of_two_tiny(log_weight: float, expected: list[int]) -> None:
    mixture = mock_mixture_of(2).with_log_weights([0.0, log_weight])

    zero_weight = zero_weight_components(mixture)

    np.testing.assert_array_equal(zero_weight, expected)


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([1.0, 0.0], id="with-zero-weight"),
        pytest.param([0.5, 0.5], id="without-zero-weight"),
    ],
)
def test_zero_weight_indices_are_a_one_dimensional_integer_array(weights: list[float]) -> None:
    mixture = mock_mixture_of(len(weights), weights=weights)

    zero_weight = zero_weight_components(mixture)

    assert zero_weight.ndim == 1
    assert zero_weight.dtype.kind == "i"
