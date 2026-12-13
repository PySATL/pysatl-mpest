"""Unit tests of the result classes of the structure selection: ``ComponentCountResult`` and its subclasses."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import FrozenInstanceError

import pytest
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.structure_selection import (
    ComponentCountResult,
    FittedStructureCandidate,
    StructureCandidate,
    StructureRanking,
)

from tests.helpers.estimator_data import normal
from tests.helpers.families import family


def _mixture() -> MixtureModel:
    return MixtureModel([normal(0.0, 1.0)])


class TestComponentCountResult:
    def test_stores_k_and_mixture(self) -> None:
        mixture = _mixture()

        result = ComponentCountResult(k=1, mixture=mixture)

        assert result.k == 1
        assert result.mixture is mixture

    def test_stores_none_mixture(self) -> None:
        result = ComponentCountResult(k=2, mixture=None)

        assert result.k == 2  # noqa: PLR2004
        assert result.mixture is None

    def test_rejects_assignment_to_field(self) -> None:
        result = ComponentCountResult(k=1, mixture=None)

        with pytest.raises(FrozenInstanceError):
            result.k = 2  # type: ignore[misc]


class TestStructureCandidate:
    @pytest.mark.parametrize(
        "names",
        [
            pytest.param([FamilyName.NORMAL], id="one-family"),
            pytest.param([FamilyName.NORMAL, FamilyName.EXPONENTIAL, FamilyName.NORMAL], id="repeated-family"),
        ],
    )
    def test_k_is_the_number_of_families(self, names: list[FamilyName]) -> None:
        families = tuple(family(name) for name in names)

        candidate = StructureCandidate(families=families, mixture=None, score=None)

        assert candidate.k == len(names)
        assert candidate.families == families

    def test_rejects_k_in_constructor(self) -> None:
        with pytest.raises(TypeError, match="k"):
            StructureCandidate(k=2, families=(family(FamilyName.NORMAL),), mixture=None, score=None)  # type: ignore[call-arg]

    def test_rejects_assignment_to_k(self) -> None:
        candidate = StructureCandidate(families=(family(FamilyName.NORMAL),), mixture=None, score=None)

        with pytest.raises(FrozenInstanceError):
            candidate.k = 3  # type: ignore[misc]

    def test_is_a_component_count_result(self) -> None:
        candidate = StructureCandidate(families=(family(FamilyName.NORMAL),), mixture=None, score=None)

        assert isinstance(candidate, ComponentCountResult)


class TestFittedStructureCandidate:
    def test_stores_mixture_and_score_and_derives_k(self) -> None:
        mixture = _mixture()
        families = (family(FamilyName.NORMAL), family(FamilyName.EXPONENTIAL))

        candidate = FittedStructureCandidate(families=families, mixture=mixture, score=0.5)

        assert candidate.mixture is mixture
        assert candidate.score == 0.5  # noqa: PLR2004
        assert candidate.k == 2  # noqa: PLR2004
        assert candidate.families == families

    def test_is_a_structure_candidate(self) -> None:
        candidate = FittedStructureCandidate(families=(family(FamilyName.NORMAL),), mixture=_mixture(), score=1.0)

        assert isinstance(candidate, StructureCandidate)

    def test_rejects_k_in_constructor(self) -> None:
        with pytest.raises(TypeError, match="k"):
            FittedStructureCandidate(
                k=1,  # type: ignore[call-arg]
                families=(family(FamilyName.NORMAL),),
                mixture=_mixture(),
                score=1.0,
            )


class TestStructureRanking:
    def test_best_is_the_first_candidate_even_if_a_later_score_is_smaller(self) -> None:
        first = FittedStructureCandidate(families=(family(FamilyName.NORMAL),), mixture=_mixture(), score=2.0)
        second = FittedStructureCandidate(families=(family(FamilyName.EXPONENTIAL),), mixture=_mixture(), score=1.0)

        ranking = StructureRanking(candidates=(first, second))

        assert ranking.best is first
        assert ranking.candidates == (first, second)

    def test_rejects_empty_candidates(self) -> None:
        with pytest.raises(ValueError, match=r"^candidates must not be empty\.$"):
            StructureRanking(candidates=())

    def test_rejects_assignment_to_candidates(self) -> None:
        candidate = FittedStructureCandidate(families=(family(FamilyName.NORMAL),), mixture=_mixture(), score=1.0)
        ranking = StructureRanking(candidates=(candidate,))

        with pytest.raises(FrozenInstanceError):
            ranking.candidates = ()  # type: ignore[misc]
