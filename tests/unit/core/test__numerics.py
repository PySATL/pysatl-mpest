"""Unit tests for ``check_positive_float`` of the shared numerical constants."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import cast

import numpy as np
import pytest
from pysatl_mpest.core._numerics import RELATIVE_WIDTH_TOLERANCE, check_positive_float


@pytest.mark.parametrize(
    "value",
    [0.1, 1, np.float32(0.5), np.int64(2)],
    ids=["python-float", "python-int", "numpy-float32", "numpy-int64"],
)
def test_returns_the_value_as_float(value: object) -> None:
    result = check_positive_float(cast(float, value), "coefficient")

    assert type(result) is float
    assert result == float(cast(float, value))


@pytest.mark.parametrize(
    "value",
    [True, "0.1", None],
    ids=["bool", "string", "none"],
)
def test_rejects_a_value_that_is_not_a_real_number(value: object) -> None:
    with pytest.raises(TypeError, match="coefficient"):
        check_positive_float(cast(float, value), "coefficient")


@pytest.mark.parametrize(
    "value",
    [0.0, -1e-6, float("nan"), float("inf"), float("-inf")],
    ids=["zero", "negative", "nan", "positive-inf", "negative-inf"],
)
def test_rejects_a_value_that_is_not_finite_and_positive(value: float) -> None:
    with pytest.raises(ValueError, match="coefficient"):
        check_positive_float(value, "coefficient")


def test_accepts_the_default_relative_width_tolerance() -> None:
    assert check_positive_float(RELATIVE_WIDTH_TOLERANCE, "coefficient") == RELATIVE_WIDTH_TOLERANCE
