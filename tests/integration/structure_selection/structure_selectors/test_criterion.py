"""Integration tests of ``CriterionStructureSelector`` with the real initializer, estimator, criterion and counts."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import pytest
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.information_criteria import BIC
from pysatl_mpest.initializers import ClusterInitializer, QuantilePartitioner, RefiningInitializer
from pysatl_mpest.kde import SilvermanSelector
from pysatl_mpest.optimizers import ScipyNelderMead
from pysatl_mpest.structure_selection import CriterionStructureSelector, KDEPeaksCountSelector

from tests.helpers.families import family

NORMAL = FamilyName.NORMAL
EXPONENTIAL = FamilyName.EXPONENTIAL


def _sample() -> np.ndarray:
    mixture = MixtureModel([family(EXPONENTIAL)(lambda_=1.0), family(NORMAL)(mu=8.0, sigma=1.0)], [0.6, 0.4])
    return mixture.generate(300, random_state=42)


def _em() -> EM:
    return EM([StepBreakpointer(20)], [], ScipyNelderMead())


def _pool() -> set[ParametricFamily]:
    return {family(NORMAL), family(EXPONENTIAL)}


def _assert_same_mixture(actual: MixtureModel, expected: MixtureModel) -> None:
    np.testing.assert_allclose(actual.weights, expected.weights)
    assert len(actual.components) == len(expected.components)
    for actual_component, expected_component in zip(actual.components, expected.components):
        assert actual_component.parameters.keys() == expected_component.parameters.keys()
        for key, value in expected_component.parameters.items():
            assert actual_component.parameters[key] == pytest.approx(value)


def test_each_candidate_matches_manual_refining_fit() -> None:
    X = _sample()
    initializer = ClusterInitializer(QuantilePartitioner())
    em = _em()
    selector = CriterionStructureSelector(BIC(), _pool(), max_components=2, initializer=initializer, estimator=em)
    exponential, normal = family(EXPONENTIAL), family(NORMAL)
    # The candidates in the order of the enumeration, each with the child of the generator that fits it.
    enumeration = [
        (exponential,),
        (normal,),
        (exponential, exponential),
        (exponential, normal),
        (normal, normal),
    ]

    ranking = selector.rank(X, random_state=42)

    by_families = {candidate.families: candidate for candidate in ranking.candidates}
    assert set(by_families) == set(enumeration)
    children = np.random.default_rng(42).spawn(len(enumeration))
    refining = RefiningInitializer(initializer, em)
    for families, child in zip(enumeration, children):
        expected_mixture = refining.initialize(X, families, random_state=child)
        candidate = by_families[families]

        _assert_same_mixture(candidate.mixture, expected_mixture)
        assert candidate.score == pytest.approx(BIC().score(X, expected_mixture))


def test_two_stage_fits_only_the_count_of_the_count_selector() -> None:
    X = _sample()
    count_selector = KDEPeaksCountSelector(SilvermanSelector(), max_components=3)
    expected_k = count_selector.select(X).k
    selector = CriterionStructureSelector(
        BIC(),
        _pool(),
        max_components=3,
        initializer=ClusterInitializer(QuantilePartitioner()),
        count_selector=count_selector,
    )

    ranking = selector.rank(X, random_state=42)

    assert {candidate.k for candidate in ranking.candidates} == {expected_k}
    # Multisets of size k from two families: k + 1 of them.
    assert len(ranking.candidates) == expected_k + 1
