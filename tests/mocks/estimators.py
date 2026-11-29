"""Shared test doubles of estimators."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable
from typing import Any

from numpy.typing import ArrayLike
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import BaseEstimator

type Result = Callable[[MixtureModel], MixtureModel]


class RecordingEstimator(BaseEstimator):
    """Estimator that records its arguments and returns a scripted result."""

    def __init__(self, result: Result | None = None) -> None:
        self._result = result if result is not None else lambda mixture: mixture
        self.calls: list[tuple[ArrayLike, MixtureModel, dict[str, Any]]] = []

    def fit(self, X: ArrayLike, mixture: MixtureModel, tolerance: float = 1e-3, *, groups: Any = None) -> MixtureModel:
        self.calls.append((X, mixture, {"tolerance": tolerance, "groups": groups}))
        return self._result(mixture)
