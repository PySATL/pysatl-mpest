"""Unit tests for the method of moments estimation formulas and the component estimator."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Mapping

import numpy as np
import pytest
from hypothesis import given
from numpy.testing import assert_allclose
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.initializers.cluster.component_estimators.moments_component_estimator import (
    MomentsComponentEstimator,
    _continuous_uniform_standard,
    _exponential_rate,
    _normal_mean_std,
)
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.families import family
from tests.helpers.partitions import partition_inputs, random_partition

type Formula = Callable[[UnivariateFloatArray, UnivariateFloatArray, Mapping[str, float]], dict[str, float]]


class TestNormalMeanStd:
    """Mean and standard deviation of a cluster."""

    def test_returns_mean_and_standard_deviation_without_fixed_parameters(self) -> None:
        X = np.array([4, 5, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)

        result = _normal_mean_std(X, h, {})

        assert result == {"mu": 5.0, "sigma": 0.816496580927726}
        assert all(type(value) is float for value in result.values())

    def test_deviation_is_taken_around_fixed_mean(self) -> None:
        X = np.array([4, 5, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)

        result = _normal_mean_std(X, h, {"mu": 0})

        assert result == {"sigma": 5.066228051190222}
        assert all(type(value) is float for value in result.values())

    def test_fixed_standard_deviation_is_not_returned(self) -> None:
        X = np.array([4, 5, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)

        result = _normal_mean_std(X, h, {"sigma": 2.0})

        assert result == {"mu": 5.0}
        assert all(type(value) is float for value in result.values())

    def test_cluster_of_one_point_gives_zero_standard_deviation(self) -> None:
        X = np.array([5, 100], dtype=np.float64)
        h = np.array([1, 0], dtype=np.float64)

        result = _normal_mean_std(X, h, {})

        assert result == {"mu": 5.0, "sigma": 0.0}


@given(partition_inputs())
def test_unfixed_normal_parameters_match_cluster_moments(inputs: tuple[UnivariateFloatArray, int, int]) -> None:
    X, k, seed = inputs
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]

    free = _normal_mean_std(X, h, {})

    atol = 1e-12 * (1 + np.abs(points).max())
    assert_allclose(free["mu"], points.mean(), rtol=0, atol=atol)
    assert_allclose(free["sigma"], points.std(), rtol=0, atol=atol)


@given(partition_inputs())
def test_fixed_mean_gives_root_mean_square_deviation_from_it(
    inputs: tuple[UnivariateFloatArray, int, int],
) -> None:
    X, k, seed = inputs
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]

    free = _normal_mean_std(X, h, {"mu": 1.5})

    atol = 1e-12 * (1 + np.abs(points).max())
    assert set(free) == {"sigma"}
    assert_allclose(free["sigma"], np.sqrt(np.mean((points - 1.5) ** 2)), rtol=0, atol=atol)


class TestExponentialRate:
    """Inverse mean of a cluster."""

    def test_returns_inverse_cluster_mean(self) -> None:
        X = np.array([1, 2, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)

        result = _exponential_rate(X, h, {})

        assert result == {"lambda_": 1 / 3}
        assert all(type(value) is float for value in result.values())

    @pytest.mark.parametrize(
        ("x_values", "expected"),
        [
            pytest.param([-1, 5, 100], 0.5, id="point-outside-support"),
            pytest.param([-5, 1, 100], -0.5, id="negative-mean"),
        ],
    )
    def test_returns_inadmissible_values_without_error(self, x_values: list[float], expected: float) -> None:
        X = np.array(x_values, dtype=np.float64)
        h = np.array([1, 1, 0], dtype=np.float64)

        result = _exponential_rate(X, h, {})

        assert result == {"lambda_": expected}


@given(partition_inputs())
def test_exponential_rate_times_cluster_mean_is_one(inputs: tuple[UnivariateFloatArray, int, int]) -> None:
    X, k, seed = inputs
    X = np.abs(X) + 1.0
    h = random_partition(len(X), k, seed)[:, 0]

    free = _exponential_rate(X, h, {})

    assert free["lambda_"] * X[h > 0].mean() == pytest.approx(1.0, rel=1e-12)


class TestContinuousUniformStandard:
    """Interval from the mean and the standard deviation of a cluster."""

    def test_returns_interval_of_cluster_mean_and_standard_deviation(self) -> None:
        X = np.array([0, 1, 2, 3, 4, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 1, 1, 0], dtype=np.float64)

        result = _continuous_uniform_standard(X, h, {})

        assert result == {
            "lower_bound": pytest.approx(2 - np.sqrt(6), rel=1e-12),
            "upper_bound": pytest.approx(2 + np.sqrt(6), rel=1e-12),
        }
        assert set(result) == {"lower_bound", "upper_bound"}
        assert all(type(value) is float for value in result.values())

    def test_interval_may_not_cover_cluster_point(self) -> None:
        X = np.array([0, 1, 2, 3, 10, -50], dtype=np.float64)
        h = np.array([1, 1, 1, 1, 1, 0], dtype=np.float64)

        result = _continuous_uniform_standard(X, h, {})

        assert result == {
            "lower_bound": pytest.approx(3.2 - np.sqrt(3 * 12.56), rel=1e-12),
            "upper_bound": pytest.approx(3.2 + np.sqrt(3 * 12.56), rel=1e-12),
        }
        assert result["upper_bound"] < X[4]

    @pytest.mark.parametrize(
        ("x_values", "fixed", "expected"),
        [
            pytest.param(
                [0, 1, 2, 3, 10, -50],
                {"lower_bound": 0.0},
                {"upper_bound": pytest.approx(6.4, rel=1e-12)},
                id="fixed-lower",
            ),
            pytest.param(
                [0, 1, 2, 3, 4, 100],
                {"upper_bound": 9.0},
                {"lower_bound": pytest.approx(-5.0, rel=1e-12)},
                id="fixed-upper",
            ),
        ],
    )
    def test_estimated_bound_is_reflection_of_fixed_bound_about_cluster_mean(
        self, x_values: list[float], fixed: dict[str, float], expected: dict[str, float]
    ) -> None:
        X = np.array(x_values, dtype=np.float64)
        h = np.array([1, 1, 1, 1, 1, 0], dtype=np.float64)

        result = _continuous_uniform_standard(X, h, fixed)

        assert result == expected
        assert all(type(value) is float for value in result.values())

    @pytest.mark.parametrize(
        ("fixed", "expected"),
        [
            pytest.param({"lower_bound": 5.0}, {"upper_bound": -1.0}, id="fixed-lower"),
            pytest.param({"upper_bound": 1.0}, {"lower_bound": 3.0}, id="fixed-upper"),
        ],
    )
    def test_fixed_bound_beyond_cluster_mean_gives_empty_interval_without_error(
        self, fixed: dict[str, float], expected: dict[str, float]
    ) -> None:
        X = np.array([0, 1, 2, 3, 4, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 1, 1, 0], dtype=np.float64)

        result = _continuous_uniform_standard(X, h, fixed)

        assert result == expected
        assert all(type(value) is float for value in result.values())

    def test_cluster_of_one_point_gives_equal_bounds(self) -> None:
        X = np.array([3, 100, -50], dtype=np.float64)
        h = np.array([1, 0, 0], dtype=np.float64)

        result = _continuous_uniform_standard(X, h, {})

        assert result == {"lower_bound": 3.0, "upper_bound": 3.0}


@given(partition_inputs())
def test_uniform_interval_has_cluster_mean_as_midpoint_and_cluster_deviation_as_scale(
    inputs: tuple[UnivariateFloatArray, int, int],
) -> None:
    X, k, seed = inputs
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]

    free = _continuous_uniform_standard(X, h, {})

    atol = 1e-12 * (1 + np.abs(points).max())
    assert_allclose((free["lower_bound"] + free["upper_bound"]) / 2, points.mean(), rtol=0, atol=atol)
    assert_allclose((free["upper_bound"] - free["lower_bound"]) / (2 * np.sqrt(3)), points.std(), rtol=0, atol=atol)


@given(partition_inputs())
def test_fixed_and_estimated_bounds_are_symmetric_about_cluster_mean(
    inputs: tuple[UnivariateFloatArray, int, int],
) -> None:
    X, k, seed = inputs
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]

    free = _continuous_uniform_standard(X, h, {"lower_bound": 1.5})

    atol = 1e-12 * (1 + np.abs(points).max())
    assert set(free) == {"upper_bound"}
    assert_allclose((1.5 + free["upper_bound"]) / 2, points.mean(), rtol=0, atol=atol)


class TestInputs:
    """Treatment of the arrays and the mapping passed to a formula."""

    @pytest.mark.parametrize(
        ("formula", "fixed"),
        [
            pytest.param(_normal_mean_std, {"mu": 0.0}, id="normal"),
            pytest.param(_exponential_rate, {}, id="exponential"),
            pytest.param(_continuous_uniform_standard, {"lower_bound": 0.0}, id="uniform"),
        ],
    )
    def test_read_only_arrays_are_accepted_and_inputs_are_not_changed(
        self, formula: Formula, fixed: dict[str, float]
    ) -> None:
        X = np.array([2, 7, 3, 100, -50], dtype=np.float64)
        h = np.array([1, 1, 1, 0, 0], dtype=np.float64)
        X.flags.writeable = False
        h.flags.writeable = False
        X_before = X.copy()
        h_before = h.copy()
        fixed_before = fixed.copy()

        formula(X, h, fixed)

        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(h, h_before)
        assert fixed == fixed_before


class TestEstimator:
    """Choice of the formula by the family and its parametrization."""

    @pytest.mark.parametrize(
        "make_family",
        [
            pytest.param(lambda: family(FamilyName.NORMAL), id="normal"),
            pytest.param(lambda: family(FamilyName.EXPONENTIAL), id="exponential"),
            pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM), id="uniform"),
        ],
    )
    def test_supports_registered_base_parametrizations(self, make_family: Callable[[], ParametricFamily]) -> None:
        assert MomentsComponentEstimator().supports(make_family()) is True

    @pytest.mark.parametrize(
        "make_family",
        [
            pytest.param(lambda: family(FamilyName.NORMAL).view(parametrization_name="meanVar"), id="normal-meanVar"),
            pytest.param(lambda: family(FamilyName.NORMAL).view(parametrization_name="meanPrec"), id="normal-meanPrec"),
            pytest.param(
                lambda: family(FamilyName.NORMAL).view(parametrization_name="exponential"), id="normal-exponential"
            ),
            pytest.param(
                lambda: family(FamilyName.EXPONENTIAL).view(parametrization_name="scale"), id="exponential-scale"
            ),
            pytest.param(
                lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(parametrization_name="meanWidth"),
                id="uniform-meanWidth",
            ),
            pytest.param(
                lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(parametrization_name="minRange"),
                id="uniform-minRange",
            ),
        ],
    )
    def test_does_not_support_other_parametrizations(self, make_family: Callable[[], ParametricFamily]) -> None:
        assert MomentsComponentEstimator().supports(make_family()) is False

    @pytest.mark.parametrize(
        ("make_family", "formula"),
        [
            pytest.param(lambda: family(FamilyName.NORMAL), _normal_mean_std, id="normal"),
            pytest.param(lambda: family(FamilyName.EXPONENTIAL), _exponential_rate, id="exponential"),
            pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM), _continuous_uniform_standard, id="uniform"),
        ],
    )
    def test_estimate_applies_formula_of_family(
        self, make_family: Callable[[], ParametricFamily], formula: Formula
    ) -> None:
        X = np.array([1, 2, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)

        estimate = MomentsComponentEstimator().estimate(X, h, make_family())

        assert estimate == formula(X, h, {})

    def test_unsupported_parametrization_raises_dispatch_error(self) -> None:
        X = np.array([1, 2, 6, 100], dtype=np.float64)
        h = np.array([1, 1, 1, 0], dtype=np.float64)
        mean_var = family(FamilyName.NORMAL).view(parametrization_name="meanVar")

        with pytest.raises(NotImplementedError, match=r"'Normal'.*'meanVar'"):
            MomentsComponentEstimator().estimate(X, h, mean_var)
