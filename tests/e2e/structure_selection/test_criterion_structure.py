"""End-to-end scenarios of the selection of the structure by an information criterion (STRUC-09, STRUC-13, STRUC-26)."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.information_criteria import BIC
from pysatl_mpest.initializers import ClusterInitializer, KMeansPartitioner, MultiStartRefiningInitializer
from pysatl_mpest.kde import SilvermanSelector
from pysatl_mpest.optimizers import ScipyNelderMead
from pysatl_mpest.structure_selection import (
    ComponentCountResult,
    ComponentCountSelector,
    CriterionStructureSelector,
    KDEPeaksCountSelector,
)
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.families import family

PAIR_SIZE = 2
PAIRS = 3  # the multisets of size 2 from two families: (E,E), (E,N), (N,N)


def _sample() -> UnivariateFloatArray:
    mixture = MixtureModel(
        [family(FamilyName.EXPONENTIAL)(lambda_=1.0), family(FamilyName.NORMAL)(mu=8.0, sigma=1.0)], [0.6, 0.4]
    )
    return mixture.generate(1000, random_state=42)


def _selector(count_selector: ComponentCountSelector[ComponentCountResult] | None = None) -> CriterionStructureSelector:
    initializer = MultiStartRefiningInitializer(
        ClusterInitializer(KMeansPartitioner()),
        EM([StepBreakpointer(20)], [], ScipyNelderMead()),
        n_init=3,
    )
    return CriterionStructureSelector(
        BIC(),
        {family(FamilyName.NORMAL), family(FamilyName.EXPONENTIAL)},
        max_components=3,
        initializer=initializer,
        count_selector=count_selector,
    )


def test_selects_exponential_and_normal_components() -> None:
    X = _sample()

    result = _selector().select(X, random_state=42)

    assert tuple(str(f.name) for f in result.families) == ("Exponential", "Normal")


def test_two_stage_selects_the_same_structure() -> None:
    X = _sample()
    count_selector = KDEPeaksCountSelector(SilvermanSelector(), max_components=3)

    result = _selector(count_selector).select(X, random_state=42)
    ranking = _selector(count_selector).rank(X, random_state=42)

    assert tuple(str(f.name) for f in result.families) == ("Exponential", "Normal")
    assert len(ranking.candidates) == PAIRS
    assert {candidate.k for candidate in ranking.candidates} == {PAIR_SIZE}


def test_one_seed_reproduces_the_ranking() -> None:
    X = _sample()
    selector = _selector()

    first = selector.rank(X, random_state=42)
    second = selector.rank(X, random_state=42)

    assert [(c.families, c.score) for c in first.candidates] == [(c.families, c.score) for c in second.candidates]
