"""Unit tests of the role ``StructureSelector`` with its methods ``rank`` and ``select``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.structure_selection import (
    ComponentCountResult,
    ComponentCountSelector,
    FittedStructureCandidate,
    StructureRanking,
    StructureSelector,
)
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.estimator_data import normal
from tests.helpers.families import family

type RankScript = Callable[[UnivariateFloatArray, np.random.Generator], StructureRanking[FittedStructureCandidate]]


class ScriptedStructureSelector(StructureSelector[FittedStructureCandidate]):
    """Selector that records the sample and the generator it gets in ``_rank`` and returns a script's ranking."""

    def __init__(self, max_components: int, script: RankScript) -> None:
        super().__init__(max_components)
        self._script = script
        self.calls: list[tuple[UnivariateFloatArray, np.random.Generator]] = []

    def _rank(self, X: UnivariateFloatArray, rng: np.random.Generator) -> StructureRanking[FittedStructureCandidate]:
        self.calls.append((X, rng))
        return self._script(X, rng)


def _ranking() -> StructureRanking[FittedStructureCandidate]:
    best = FittedStructureCandidate(
        families=(family(FamilyName.NORMAL), family(FamilyName.EXPONENTIAL)),
        mixture=MixtureModel([normal(0.0, 1.0)]),
        score=1.0,
    )
    worse = FittedStructureCandidate(
        families=(family(FamilyName.NORMAL),),
        mixture=MixtureModel([normal(0.0, 1.0)]),
        score=2.0,
    )
    return StructureRanking(candidates=(best, worse))


def _count_of(selector: ComponentCountSelector[ComponentCountResult]) -> int:
    return selector.select([1.0, 2.0], random_state=0).k


def test_rank_returns_the_ranking_of_the_role_as_is() -> None:
    ranking = _ranking()
    selector = ScriptedStructureSelector(3, lambda X, rng: ranking)

    assert selector.rank([1.0, 2.0], random_state=0) is ranking


def test_rank_passes_a_read_only_float64_copy_of_the_sample() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())
    sample = np.array([1.0, 2.0, 3.0])

    selector.rank(sample, random_state=0)

    ((received, _),) = selector.calls
    assert received.dtype == np.float64
    np.testing.assert_array_equal(received, [1.0, 2.0, 3.0])
    assert not received.flags.writeable
    assert received is not sample
    assert sample.flags.writeable


def test_rank_rejects_sample_that_is_not_one_dimensional() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())

    with pytest.raises(ValueError, match="one-dimensional"):
        selector.rank([[1.0], [2.0], [3.0]], random_state=0)
    assert selector.calls == []


def test_rank_with_integer_seed_gives_the_role_a_generator_built_from_it() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())

    selector.rank([1.0, 2.0], random_state=7)

    ((_, rng),) = selector.calls
    assert rng.bit_generator.state == np.random.default_rng(7).bit_generator.state


def test_rank_gives_the_role_the_passed_generator_as_is() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())
    rng = np.random.default_rng(7)

    selector.rank([1.0, 2.0], random_state=rng)

    ((_, received),) = selector.calls
    assert received is rng


def test_select_returns_the_best_candidate_of_the_ranking() -> None:
    ranking = _ranking()
    selector = ScriptedStructureSelector(3, lambda X, rng: ranking)

    assert selector.select([1.0, 2.0], random_state=0) is ranking.candidates[0]


def test_select_gives_the_role_the_passed_generator_as_is() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())
    rng = np.random.default_rng(7)

    selector.select([1.0, 2.0], random_state=rng)

    ((_, received),) = selector.calls
    assert received is rng


def test_select_result_has_k_equal_to_the_number_of_families() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())

    result = selector.select([1.0, 2.0], random_state=0)

    assert result.k == len(result.families) == 2  # noqa: PLR2004


def test_structure_selector_is_a_component_count_selector() -> None:
    selector = ScriptedStructureSelector(3, lambda X, rng: _ranking())

    assert isinstance(selector, ComponentCountSelector)
    assert _count_of(selector) == 2  # noqa: PLR2004


@pytest.mark.parametrize("method", ["rank", "select"])
def test_error_of_the_role_passes_through_unchanged(method: str) -> None:
    error = RuntimeError("scripted failure")

    def script(X: UnivariateFloatArray, rng: np.random.Generator) -> StructureRanking[FittedStructureCandidate]:
        raise error

    selector = ScriptedStructureSelector(3, script)

    with pytest.raises(RuntimeError) as info:
        getattr(selector, method)([1.0, 2.0], random_state=0)
    assert info.value is error
