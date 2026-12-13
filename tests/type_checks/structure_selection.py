"""Probe of the result types that ``mypy`` infers from ``ResultT`` of the selector roles."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import assert_type

import numpy as np
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.structure_selection import (
    ComponentCountResult,
    ComponentCountSelector,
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
