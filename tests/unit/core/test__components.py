"""
Unit tests of the data types that the component helpers exchange with a pysatl-core distribution.

A stub stands in for the distribution, so the tests can choose what it receives and what it returns.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_core.types import CharacteristicName
from pysatl_mpest.core import _components as cc

from tests.helpers.math_assertions import assert_is_array_type, assert_is_scalar_type
from tests.mocks.distributions import MockContinuousDistribution


class RecordingComponent:
    """A stand-in for a distribution that records the data it gets and returns a prepared result."""

    def __init__(self, result: ArrayLike) -> None:
        self.result = result
        self.received_name: CharacteristicName | None = None
        self.received_data: np.ndarray | None = None

    def calculate_characteristic(self, name: CharacteristicName, X: np.ndarray) -> ArrayLike:
        self.received_name, self.received_data = name, X
        return self.result


def component_returning(result: ArrayLike) -> tuple[ParametricFamilyDistribution, RecordingComponent]:
    stub = RecordingComponent(result)
    return cast(ParametricFamilyDistribution, stub), stub


evaluation_cases = pytest.mark.parametrize(
    ("helper", "name"),
    [(cc.lpdf, CharacteristicName.LPDF), (cc.pdf, CharacteristicName.PDF)],
    ids=["lpdf", "pdf"],
)


@evaluation_cases
def test_asks_for_the_right_characteristic(helper, name) -> None:
    component, stub = component_returning(np.zeros(2))

    helper(component, [1.0, 2.0])

    assert stub.received_name == name


@evaluation_cases
@pytest.mark.parametrize(
    "data",
    [[1, 2], np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.float32)],
    ids=["list", "int32", "float32"],
)
def test_gives_float64_data_to_the_component(helper, name, data) -> None:
    component, stub = component_returning(np.zeros(2))

    helper(component, data)

    assert stub.received_data is not None
    assert stub.received_data.dtype == np.float64


@evaluation_cases
@pytest.mark.parametrize("dtype", [np.int32, np.float32], ids=["int32", "float32"])
def test_returns_float64_whatever_the_component_returns(helper, name, dtype) -> None:
    component, _ = component_returning(np.array([1, 2], dtype=dtype))

    assert_is_array_type(helper(component, [1.0, 2.0]), (2,))


@evaluation_cases
def test_returns_a_float64_scalar_for_a_scalar_result(helper, name) -> None:
    component, _ = component_returning(np.float32(0.5))

    assert_is_scalar_type(helper(component, 1.0))


@evaluation_cases
def test_returns_an_array_for_a_one_element_array(helper, name) -> None:
    component, _ = component_returning(np.array([0.5]))

    assert_is_array_type(helper(component, [1.0]), (1,))


def test_ppf_asks_the_component_for_quantiles_of_an_array() -> None:
    component = cast(ParametricFamilyDistribution, MockContinuousDistribution())
    q = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    result = cc.ppf(component, q)

    assert_is_array_type(result, (2, 3))
    np.testing.assert_array_equal(result, q)


def test_ppf_returns_a_scalar_for_a_scalar_probability() -> None:
    component = cast(ParametricFamilyDistribution, MockContinuousDistribution())

    result = cc.ppf(component, 0.25)

    assert_is_scalar_type(result)
    assert result == 0.25  # noqa: PLR2004


def test_interquartile_width_is_the_difference_of_the_quartiles_as_a_float() -> None:
    component, stub = component_returning(np.array([1.0, 3.5]))

    result = cc.interquartile_width(component)

    assert stub.received_name == CharacteristicName.PPF
    assert stub.received_data is not None
    np.testing.assert_array_equal(stub.received_data, [0.25, 0.75])
    assert type(result) is float
    assert result == 2.5  # noqa: PLR2004
