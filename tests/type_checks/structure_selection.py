"""Probe of the result types that ``mypy`` infers from ``ResultT`` of the selector roles."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import assert_type

import numpy as np
from pysatl_core.families import ParametricFamily
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import BIC, InformationCriterion
from pysatl_mpest.initializers import ClusterInitializer, Initializer, QuantilePartitioner
from pysatl_mpest.structure_selection import (
    BootstrapLRTCountSelector,
    ComponentCountResult,
    ComponentCountSelector,
    CriterionStructureSelector,
    FittedStructureCandidate,
    KDEPeaksCountSelector,
    StructureRanking,
    StructureSelector,
)
from pysatl_mpest.typings import UnivariateFloatArray


class FittedSelector(StructureSelector[FittedStructureCandidate]):
    def _rank(self, X: UnivariateFloatArray, rng: np.random.Generator) -> StructureRanking[FittedStructureCandidate]:
        raise NotImplementedError


def count_of(selector: ComponentCountSelector[ComponentCountResult]) -> int:
    return selector.select([1.0]).k


def probe(selector: FittedSelector, X: list[float]) -> None:
    assert_type(selector.select(X), FittedStructureCandidate)
    assert_type(selector.select(X).mixture, MixtureModel)
    assert_type(selector.select(X).score, float)
    assert_type(selector.rank(X), StructureRanking[FittedStructureCandidate])
    assert_type(selector.rank(X).best.mixture, MixtureModel)
    count_of(selector)
    assert_type(ComponentCountResult(k=1, mixture=None).mixture, MixtureModel | None)
    assert_type(KDEPeaksCountSelector(1.0, 3).select(X), ComponentCountResult)
    count_of(KDEPeaksCountSelector(1.0, 3))


def bootstrap_lrt_probe(family: ParametricFamily, initializer: Initializer, X: list[float]) -> None:
    selector = BootstrapLRTCountSelector(family, 3, initializer)
    assert_type(selector.select(X), ComponentCountResult)
    count_of(selector)


def criterion_probe(
    criterion: InformationCriterion,
    pool: set[ParametricFamily],
    initializer: Initializer,
    count_selector: ComponentCountSelector[ComponentCountResult],
    X: list[float],
) -> None:
    selector = CriterionStructureSelector(criterion, pool, 3, initializer, count_selector=count_selector)
    assert_type(selector.select(X), FittedStructureCandidate)
    assert_type(selector.select(X).mixture, MixtureModel)
    assert_type(selector.rank(X), StructureRanking[FittedStructureCandidate])
    assert_type(selector.rank(X).best.mixture, MixtureModel)
    count_of(selector)
    CriterionStructureSelector(criterion, pool, 3, initializer, count_selector=KDEPeaksCountSelector(1.0, 3))
    CriterionStructureSelector(BIC(), pool, 3, ClusterInitializer(QuantilePartitioner()))
