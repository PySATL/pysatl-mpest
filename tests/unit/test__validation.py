"""Unit tests for the argument checks shared by the modules of the library."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import re

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_core.types import FamilyName
from pysatl_mpest._validation import (
    check_finite_1d,
    check_positive_finite,
    check_positive_float,
    check_positive_int,
    check_registered_family,
)

from tests.helpers.families import family, unregistered_family

NOT_POSITIVE_FINITE = [
    pytest.param(0.0, id="zero"),
    pytest.param(-1e-6, id="negative"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="positive-inf"),
    pytest.param(float("-inf"), id="negative-inf"),
]


class TestPositiveInt:
    @pytest.mark.parametrize("value", [1, np.int64(1)], ids=["python-int", "numpy-int64"])
    def test_returns_the_value_as_int(self, value: object) -> None:
        result = check_positive_int(value, "count")

        assert type(result) is int
        assert result == 1

    @pytest.mark.parametrize(
        "value",
        [0, -1, 2.0, "3", None, True],
        ids=["zero", "negative", "float", "string", "none", "bool"],
    )
    def test_rejects_a_value_that_is_not_a_positive_integer(self, value: object) -> None:
        with pytest.raises(ValueError, match=rf"^count must be a positive integer, got {re.escape(repr(value))}\.$"):
            check_positive_int(value, "count")


class TestPositiveFloat:
    @pytest.mark.parametrize(
        "value",
        [0.1, 1, np.float32(0.5), np.int64(2)],
        ids=["python-float", "python-int", "numpy-float32", "numpy-int64"],
    )
    def test_returns_the_value_as_float(self, value: float) -> None:
        result = check_positive_float(value, "coefficient")

        assert type(result) is float
        assert result == float(value)

    @pytest.mark.parametrize("value", [True, "0.1", None], ids=["bool", "string", "none"])
    def test_rejects_a_value_that_is_not_a_real_number(self, value: object) -> None:
        with pytest.raises(TypeError, match=rf"^coefficient must be a real number, got {re.escape(repr(value))}\.$"):
            check_positive_float(value, "coefficient")

    @pytest.mark.parametrize("value", NOT_POSITIVE_FINITE)
    def test_rejects_a_value_that_is_not_positive_and_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match="^coefficient must be a positive finite number"):
            check_positive_float(value, "coefficient")


class TestPositiveFinite:
    @pytest.mark.parametrize("value", [1e-300, 1, np.float64(0.5)], ids=["tiny", "python-int", "numpy-float64"])
    def test_accepts_a_positive_finite_number(self, value: float) -> None:
        check_positive_finite(value, "bandwidth")

    @pytest.mark.parametrize("value", NOT_POSITIVE_FINITE)
    def test_rejects_other_numbers(self, value: float) -> None:
        with pytest.raises(ValueError, match=rf"^bandwidth must be a positive finite number, got {value!r}\.$"):
            check_positive_finite(value, "bandwidth")


class TestFinite1d:
    def test_returns_a_read_only_float64_copy(self) -> None:
        values = np.array([3, 1, 2])

        result = check_finite_1d(values, "X")

        np.testing.assert_array_equal(result, [3.0, 1.0, 2.0])
        assert result.dtype == np.float64
        assert not result.flags.writeable
        assert not np.shares_memory(result, values)
        assert values.flags.writeable

    def test_copies_a_float64_array(self) -> None:
        values = np.array([1.0, 2.0])

        result = check_finite_1d(values, "X")

        assert not np.shares_memory(result, values)
        assert values.flags.writeable

    def test_accepts_an_empty_array(self) -> None:
        assert check_finite_1d([], "X").shape == (0,)

    @pytest.mark.parametrize(
        ("values", "shape"),
        [pytest.param(1.0, "()", id="scalar"), pytest.param([[1.0], [2.0]], "(2, 1)", id="column")],
    )
    def test_rejects_an_array_that_is_not_one_dimensional(self, values: ArrayLike, shape: str) -> None:
        expected = f"grid must be one-dimensional, got an array of shape {shape}."

        with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
            check_finite_1d(values, "grid")

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "positive-inf", "negative-inf"])
    def test_rejects_values_that_are_not_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match=r"^grid must contain only finite values\.$"):
            check_finite_1d([0.0, value], "grid")


class TestRegisteredFamily:
    def test_returns_the_family_itself(self) -> None:
        normal = family(FamilyName.NORMAL)

        assert check_registered_family(normal, "family") is normal

    def test_rejects_a_value_that_is_not_a_family(self) -> None:
        with pytest.raises(TypeError, match=r"^family must be a ParametricFamily, got str\.$"):
            check_registered_family("Normal", "family")

    def test_rejects_a_view(self) -> None:
        view = family(FamilyName.NORMAL).view(mu=0.0)

        with pytest.raises(
            ValueError, match=r"^family must be a registered family; Normal is a view or is not registered\.$"
        ):
            check_registered_family(view, "family")

    def test_rejects_an_unregistered_family(self) -> None:
        with pytest.raises(ValueError, match="^family must be a registered family; Unregistered is a view"):
            check_registered_family(unregistered_family(), "family")
