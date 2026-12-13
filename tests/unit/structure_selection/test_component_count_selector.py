"""Unit tests of the role ``ComponentCountSelector`` with its template method ``select``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import re
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_mpest.structure_selection import ComponentCountResult, ComponentCountSelector
from pysatl_mpest.typings import UnivariateFloatArray

type Script = Callable[[UnivariateFloatArray, np.random.Generator], ComponentCountResult]


class ScriptedCountSelector(ComponentCountSelector[ComponentCountResult]):
    """Selector that records the sample and the generator it gets and returns the value of a script."""

    def __init__(self, max_components: int | np.integer, script: Script) -> None:
        super().__init__(max_components)
        self._script = script
        self.calls: list[tuple[UnivariateFloatArray, np.random.Generator]] = []

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
        self.calls.append((X, rng))
        return self._script(X, rng)


def _draw(X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
    return ComponentCountResult(k=int(rng.integers(1, 10**6)), mixture=None)


def _draw_k(seed: int) -> int:
    return int(np.random.default_rng(seed).integers(1, 10**6))


class TestCreation:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(1, id="one"),
            pytest.param(3, id="three"),
            pytest.param(np.int64(3), id="numpy-integer"),
        ],
    )
    def test_stores_max_components_as_int(self, value: int | np.integer) -> None:
        selector = ScriptedCountSelector(value, _draw)

        assert selector.max_components == value
        assert type(selector.max_components) is int

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(2.0, id="float"),
            pytest.param(True, id="bool"),
            pytest.param("2", id="string"),
        ],
    )
    def test_rejects_value_that_is_not_a_positive_integer(self, value: object) -> None:
        pattern = rf"^max_components must be a positive integer, got {re.escape(repr(value))}\.$"

        with pytest.raises(ValueError, match=pattern):
            ScriptedCountSelector(value, _draw)  # type: ignore[arg-type]


class TestInput:
    def test_passes_read_only_float64_copy_of_the_sample(self) -> None:
        selector = ScriptedCountSelector(3, _draw)

        selector.select([1, 2, 3], random_state=0)

        ((received, _),) = selector.calls
        assert received.dtype == np.float64
        assert received.shape == (3,)
        np.testing.assert_array_equal(received, [1.0, 2.0, 3.0])
        assert not received.flags.writeable

    def test_does_not_modify_the_callers_array(self) -> None:
        selector = ScriptedCountSelector(3, _draw)
        sample = np.array([1.0, 2.0, 3.0])

        selector.select(sample, random_state=0)

        ((received, _),) = selector.calls
        assert received is not sample
        assert sample.flags.writeable

    @pytest.mark.parametrize(
        ("sample", "shape"),
        [
            pytest.param([[1.0], [2.0], [3.0]], "(3, 1)", id="column"),
            pytest.param(1.0, "()", id="scalar"),
        ],
    )
    def test_rejects_sample_that_is_not_one_dimensional(self, sample: ArrayLike, shape: str) -> None:
        selector = ScriptedCountSelector(3, _draw)

        with pytest.raises(
            ValueError, match=rf"^X must be one-dimensional, got an array of shape {re.escape(shape)}\.$"
        ):
            selector.select(sample, random_state=0)
        assert selector.calls == []

    def test_rejects_empty_sample(self) -> None:
        selector = ScriptedCountSelector(3, _draw)

        with pytest.raises(ValueError, match=r"^X must not be empty\.$"):
            selector.select([], random_state=0)
        assert selector.calls == []

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
            pytest.param(float("-inf"), id="minus-inf"),
        ],
    )
    def test_rejects_non_finite_values(self, value: float) -> None:
        selector = ScriptedCountSelector(3, _draw)

        with pytest.raises(ValueError, match=r"^X must contain only finite values\.$"):
            selector.select([1.0, value], random_state=0)
        assert selector.calls == []

    def test_returns_the_result_of_the_script_as_is(self) -> None:
        result = ComponentCountResult(k=2, mixture=None)
        selector = ScriptedCountSelector(3, lambda X, rng: result)

        assert selector.select([1.0], random_state=0) is result

    def test_error_of_the_script_passes_through_unchanged(self) -> None:
        error = RuntimeError("scripted failure")

        def script(X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
            raise error

        selector = ScriptedCountSelector(3, script)

        with pytest.raises(RuntimeError) as info:
            selector.select([1.0], random_state=0)
        assert info.value is error


class TestRandomState:
    def test_integer_seed_reproduces_the_result_independently_of_previous_calls(self) -> None:
        selector = ScriptedCountSelector(3, _draw)

        first = selector.select([1.0, 2.0], random_state=7)
        second = selector.select([1.0, 2.0], random_state=8)
        third = selector.select([1.0, 2.0], random_state=7)

        assert first.k == third.k
        assert first.k != second.k

    def test_integer_seed_gives_the_script_a_generator_built_from_it(self) -> None:
        selector = ScriptedCountSelector(3, _draw)

        result = selector.select([1.0, 2.0], random_state=7)

        assert result.k == _draw_k(7)

    def test_passed_generator_is_used_in_place_and_advances(self) -> None:
        selector = ScriptedCountSelector(3, _draw)
        rng = np.random.default_rng(7)

        first = selector.select([1.0, 2.0], random_state=rng)
        second = selector.select([1.0, 2.0], random_state=rng)

        assert selector.calls[0][1] is rng
        assert selector.calls[1][1] is rng
        assert first.k == _draw_k(7)
        assert first.k != second.k

    def test_none_gives_fresh_generator_on_each_call(self) -> None:
        selector = ScriptedCountSelector(3, _draw)

        selector.select([1.0, 2.0], random_state=None)
        selector.select([1.0, 2.0], random_state=None)

        assert selector.calls[0][1] is not selector.calls[1][1]
