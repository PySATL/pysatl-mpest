"""Integration tests of method-of-moments component estimation on real families."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import assume, given, settings
from numpy.testing import assert_allclose
from pysatl_core.families import ParametricFamily
from pysatl_core.types import CharacteristicName, FamilyName
from pysatl_mpest.core import _components
from pysatl_mpest.initializers.cluster.component_estimators import MomentsComponentEstimator
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.families import family
from tests.helpers.partitions import partition_inputs, random_partition


def common_cluster() -> tuple[UnivariateFloatArray, UnivariateFloatArray]:
    """The sample ``[1, 2, 6, 100]`` and the cluster of its first three points."""

    X = np.array([1, 2, 6, 100], dtype=np.float64)
    h = np.array([1, 1, 1, 0], dtype=np.float64)
    return X, h


@pytest.mark.parametrize(
    "make_family",
    [
        pytest.param(lambda: family(FamilyName.NORMAL).view(mu=0), id="normal-fixed-mu"),
        pytest.param(lambda: family(FamilyName.NORMAL).view(sigma=1.0), id="normal-fixed-sigma"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(lower_bound=0.0), id="uniform-fixed-lower"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(upper_bound=9.0), id="uniform-fixed-upper"),
        pytest.param(lambda: family(FamilyName.EXPONENTIAL).view(), id="exponential-empty-view"),
    ],
)
def test_supports_views_of_registered_parametrizations(make_family: Callable[[], ParametricFamily]) -> None:
    assert MomentsComponentEstimator().supports(make_family()) is True


@pytest.mark.parametrize(
    "make_family",
    [
        pytest.param(lambda: family(FamilyName.NORMAL), id="normal"),
        pytest.param(lambda: family(FamilyName.EXPONENTIAL), id="exponential"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM), id="uniform"),
        pytest.param(lambda: family(FamilyName.NORMAL).view(mu=0), id="normal-fixed-mu"),
        pytest.param(lambda: family(FamilyName.NORMAL).view(sigma=1.0), id="normal-fixed-sigma"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(lower_bound=0.0), id="uniform-fixed-lower"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(upper_bound=9.0), id="uniform-fixed-upper"),
    ],
)
def test_returns_exactly_free_parameters_of_family(make_family: Callable[[], ParametricFamily]) -> None:
    X, h = common_cluster()
    tested_family = make_family()

    free = MomentsComponentEstimator().estimate(X, h, tested_family)

    assert set(free) == set(_components.family_free_parameter_names(tested_family))
    assert all(type(value) is float for value in free.values())


@pytest.mark.parametrize(
    ("make_family", "x_values", "h_values", "expected"),
    [
        pytest.param(
            lambda: family(FamilyName.NORMAL).view(mu=0),
            [4, 5, 6, 100],
            [1, 1, 1, 0],
            {"sigma": pytest.approx(5.066228051190222, rel=1e-12)},
            id="normal-fixed-mu",
        ),
        pytest.param(
            lambda: family(FamilyName.NORMAL).view(sigma=1.0),
            [4, 5, 6, 100],
            [1, 1, 1, 0],
            {"mu": 5.0},
            id="normal-fixed-sigma",
        ),
        pytest.param(
            lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(lower_bound=0.0),
            [0, 1, 2, 3, 10, -50],
            [1, 1, 1, 1, 1, 0],
            {"upper_bound": 6.4},
            id="uniform-fixed-lower",
        ),
        pytest.param(
            lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(upper_bound=9.0),
            [0, 1, 2, 3, 4, 100],
            [1, 1, 1, 1, 1, 0],
            {"lower_bound": -5.0},
            id="uniform-fixed-upper",
        ),
    ],
)
def test_parameters_fixed_by_view_enter_formula(
    make_family: Callable[[], ParametricFamily],
    x_values: list[float],
    h_values: list[float],
    expected: dict[str, float],
) -> None:
    X = np.array(x_values, dtype=np.float64)
    h = np.array(h_values, dtype=np.float64)

    free = MomentsComponentEstimator().estimate(X, h, make_family())

    assert free == expected


@pytest.mark.parametrize(
    "make_family",
    [
        pytest.param(lambda: family(FamilyName.NORMAL), id="normal"),
        pytest.param(lambda: family(FamilyName.EXPONENTIAL), id="exponential"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM), id="uniform"),
        pytest.param(lambda: family(FamilyName.NORMAL).view(mu=0), id="normal-fixed-mu"),
        pytest.param(lambda: family(FamilyName.NORMAL).view(sigma=1.0), id="normal-fixed-sigma"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(lower_bound=0.0), id="uniform-fixed-lower"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM).view(upper_bound=9.0), id="uniform-fixed-upper"),
    ],
)
def test_result_builds_component_of_same_family_with_fixed_parameters(
    make_family: Callable[[], ParametricFamily],
) -> None:
    X, h = common_cluster()
    tested_family = make_family()
    estimator = MomentsComponentEstimator()

    component = tested_family.distribution(**estimator.estimate(X, h, tested_family))

    assert _components.component_family_key(component) == _components.family_key(tested_family)
    assert _components.fixed_parameters(component) == _components.family_fixed_parameters(tested_family)


@pytest.mark.parametrize(
    "make_family",
    [
        pytest.param(lambda: family(FamilyName.NORMAL), id="normal"),
        pytest.param(lambda: family(FamilyName.CONTINUOUS_UNIFORM), id="uniform"),
    ],
)
@settings(deadline=None)
@given(inputs=partition_inputs())
def test_component_mean_and_standard_deviation_equal_cluster_moments(
    inputs: tuple[UnivariateFloatArray, int, int], make_family: Callable[[], ParametricFamily]
) -> None:
    X, k, seed = inputs
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]
    assume(points.std() > 1e-3 * (1 + np.abs(points).max()))
    tested_family = make_family()

    free = MomentsComponentEstimator().estimate(X, h, tested_family)
    component = tested_family.distribution(**free)

    atol = 1e-9 * (1 + np.abs(points).max())
    assert_allclose(component.query_method(CharacteristicName.MEAN)(), points.mean(), rtol=0, atol=atol)
    assert_allclose(np.sqrt(component.query_method(CharacteristicName.VAR)()), points.std(), rtol=0, atol=atol)


@settings(deadline=None)
@given(partition_inputs())
def test_exponential_component_mean_equals_cluster_mean(inputs: tuple[UnivariateFloatArray, int, int]) -> None:
    X, k, seed = inputs
    X = np.abs(X) + 1.0
    exponential = family(FamilyName.EXPONENTIAL)
    h = random_partition(len(X), k, seed)[:, 0]
    points = X[h > 0]

    free = MomentsComponentEstimator().estimate(X, h, exponential)
    component = exponential.distribution(**free)

    atol = 1e-9 * (1 + np.abs(points).max())
    assert_allclose(component.query_method(CharacteristicName.MEAN)(), points.mean(), rtol=0, atol=atol)
