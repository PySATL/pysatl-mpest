"""Unit tests of the role ``BandwidthSelector`` with its template method ``select``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from pysatl_mpest.kde import BandwidthSelector


class ScriptedSelector(BandwidthSelector):
    """Selector that records the sample it gets and returns the value of a script."""

    def __init__(self, value: Callable[[npt.NDArray[np.float64]], float]) -> None:
        self._value = value
        self.calls: list[npt.NDArray[np.float64]] = []

    def _select(self, X: npt.NDArray[np.float64]) -> float:
        self.calls.append(X)
        return self._value(X)


def test_passes_a_read_only_float64_copy_of_the_sample() -> None:
    selector = ScriptedSelector(lambda X: 1.0)

    selector.select([1, 2, 3])

    (received,) = selector.calls
    assert received.dtype == np.float64
    assert received.shape == (3,)
    np.testing.assert_array_equal(received, [1.0, 2.0, 3.0])
    assert not received.flags.writeable


def test_does_not_modify_the_callers_array() -> None:
    selector = ScriptedSelector(lambda X: 1.0)
    sample = np.array([1.0, 2.0, 3.0])

    selector.select(sample)

    (received,) = selector.calls
    assert received is not sample
    assert sample.flags.writeable


@pytest.mark.parametrize(
    ("sample", "match"),
    [
        pytest.param([[1.0], [2.0], [3.0]], r"^X must be one-dimensional, got an array of shape \(3, 1\)", id="column"),
        pytest.param(1.0, r"^X must be one-dimensional, got an array of shape \(\)", id="scalar"),
    ],
)
def test_rejects_sample_that_is_not_one_dimensional(sample: object, match: str) -> None:
    selector = ScriptedSelector(lambda X: 1.0)

    with pytest.raises(ValueError, match=match):
        selector.select(sample)
    assert selector.calls == []


@pytest.mark.parametrize(
    ("sample", "count"),
    [
        pytest.param([], 0, id="empty"),
        pytest.param([1.0], 1, id="single"),
    ],
)
def test_rejects_fewer_than_two_values(sample: list[float], count: int) -> None:
    selector = ScriptedSelector(lambda X: 1.0)

    with pytest.raises(ValueError, match=rf"^X must contain at least two values, got {count}\.$"):
        selector.select(sample)
    assert selector.calls == []


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="positive-infinity"),
        pytest.param(-np.inf, id="negative-infinity"),
    ],
)
def test_rejects_non_finite_sample_values(value: float) -> None:
    selector = ScriptedSelector(lambda X: 1.0)

    with pytest.raises(ValueError, match=r"^X must contain only finite values\.$"):
        selector.select([1.0, value, 3.0])
    assert selector.calls == []


def test_returns_bandwidth_of_select_as_float() -> None:
    selector = ScriptedSelector(lambda X: np.float64(0.25))

    result = selector.select([1.0, 2.0])

    assert result == 0.25  # noqa: PLR2004
    assert type(result) is float


@pytest.mark.parametrize(
    ("value", "text"),
    [
        pytest.param(0.0, r"0\.0", id="zero"),
        pytest.param(-1.0, r"-1\.0", id="negative"),
        pytest.param(np.inf, r"inf", id="positive-infinity"),
        pytest.param(np.nan, r"nan", id="nan"),
    ],
)
def test_rejects_bandwidth_that_is_not_positive_and_finite(value: float, text: str) -> None:
    selector = ScriptedSelector(lambda X: value)

    with pytest.raises(
        ValueError,
        match=rf"^ScriptedSelector returned the bandwidth {text}, which is not a positive finite number\.$",
    ):
        selector.select([1.0, 2.0])


def test_error_of_select_passes_through_as_same_object() -> None:
    error = ValueError("boom")

    def fail(X: npt.NDArray[np.float64]) -> float:
        raise error

    selector = ScriptedSelector(fail)

    with pytest.raises(ValueError, match="boom") as info:
        selector.select([1.0, 2.0])
    assert info.value is error
