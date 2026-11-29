"""Unit tests for the start check that ``BaseEstimator`` adds to the ``fit`` of every subclass."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import inspect
from abc import abstractmethod
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import BaseEstimator

from tests.helpers.mixtures import scripted_lpdf_mixture


class RecordingEstimator(BaseEstimator):
    """Estimator that records the arguments of every ``fit`` call and returns the start."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def fit(self, X: ArrayLike, mixture: MixtureModel, tolerance: float = 1e-3, *, groups: Any = None) -> MixtureModel:
        """Record the call."""

        self.calls.append((X, mixture, tolerance, groups))
        return mixture


class InheritingEstimator(RecordingEstimator):
    """Subclass that inherits ``fit``."""


class OverridingEstimator(RecordingEstimator):
    """Subclass that overrides ``fit`` and calls the parent one."""

    def fit(self, X: ArrayLike, mixture: MixtureModel, tolerance: float = 1e-3, *, groups: Any = None) -> MixtureModel:
        """Call the parent ``fit``."""

        return super().fit(X, mixture, tolerance, groups=groups)


class AbstractEstimator(BaseEstimator):
    """Intermediate subclass that keeps ``fit`` abstract."""

    @abstractmethod
    def fit(self, X: ArrayLike, mixture: MixtureModel) -> MixtureModel:
        """Still abstract."""


class ConcreteEstimator(AbstractEstimator):
    """Concrete subclass of the intermediate abstract one."""

    def __init__(self) -> None:
        self.calls = 0

    def fit(self, X: ArrayLike, mixture: MixtureModel) -> MixtureModel:
        """Count the call."""

        self.calls += 1
        return mixture


UNCOVERED_X = np.array([-1.0, -3.4, 2.0, -7.0, -9.0])


def uncovered_start() -> MixtureModel:
    """A start that does not cover four of the five points of ``UNCOVERED_X``."""

    return scripted_lpdf_mixture(
        [-np.inf, -np.inf, -1.0, -np.inf, -np.inf],
        [-np.inf, -np.inf, -1.0, -np.inf, -np.inf],
    )


def test_rejects_uncovered_points_with_their_count_and_first_examples() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"^4 of 5 sample points are not covered by any component of the starting mixture, "
            r"for example -1\.0, -3\.4, -7\.0\.$"
        ),
    ):
        RecordingEstimator().fit(UNCOVERED_X, uncovered_start())


def test_rejects_nan_or_positive_infinite_log_density_with_count_and_examples() -> None:
    mixture = scripted_lpdf_mixture([np.nan, -1.0, np.inf], [-1.0, -1.0, -1.0])

    with pytest.raises(
        ValueError,
        match=(
            r"^The log-density of the starting mixture is NaN or \+inf at 2 of 3 sample points, "
            r"for example 10\.0, 30\.0\.$"
        ),
    ):
        RecordingEstimator().fit(np.array([10.0, 20.0, 30.0]), mixture)


@pytest.mark.parametrize(
    ("weights", "indices"),
    [
        pytest.param([1.0, 0.0], "1", id="one-component"),
        pytest.param([0.0, 1.0, 0.0], "0, 2", id="several-components-in-ascending-order"),
    ],
)
def test_rejects_zero_weight_components_with_their_indices(weights: list[float], indices: str) -> None:
    mixture = scripted_lpdf_mixture(*([[-1.0, -1.0]] * len(weights)), weights=weights)

    with pytest.raises(
        ValueError,
        match=rf"^The starting mixture has components with zero weight, which EM never updates: {indices}\.$",
    ):
        RecordingEstimator().fit(np.array([0.0, 1.0]), mixture)


@pytest.mark.parametrize(
    ("lpdf_columns", "weights", "expected_start"),
    [
        pytest.param(
            ((-np.inf, np.nan, -1.0), (-np.inf, -1.0, -1.0)),
            [0.5, 0.5],
            r"^1 of 3 sample points are not covered by any component of the starting mixture",
            id="uncovered-point-before-nan-point",
        ),
        pytest.param(
            ((-np.inf, -1.0), (-np.inf, -1.0)),
            [1.0, 0.0],
            r"^1 of 2 sample points are not covered by any component of the starting mixture",
            id="uncovered-point-before-zero-weight",
        ),
        pytest.param(
            ((np.nan, -1.0), (-1.0, -1.0)),
            [1.0, 0.0],
            r"^The log-density of the starting mixture is NaN or \+inf at 1 of 2 sample points",
            id="nan-point-before-zero-weight",
        ),
    ],
)
def test_reports_the_first_violation_in_priority_order(
    lpdf_columns: tuple[tuple[float, ...], ...], weights: list[float], expected_start: str
) -> None:
    X = np.arange(len(lpdf_columns[0]), dtype=np.float64)
    mixture = scripted_lpdf_mixture(*lpdf_columns, weights=weights)

    with pytest.raises(ValueError, match=expected_start):
        RecordingEstimator().fit(X, mixture)


def test_rejected_start_does_not_reach_the_fit_of_the_subclass() -> None:
    estimator = RecordingEstimator()

    with pytest.raises(ValueError, match="not covered"):
        estimator.fit(UNCOVERED_X, uncovered_start())

    assert estimator.calls == []


@pytest.mark.parametrize("by_keyword", [False, True], ids=["positional", "keyword"])
def test_valid_start_reaches_the_fit_of_the_subclass_with_all_arguments(by_keyword: bool) -> None:
    X = [0.0, 1.0]
    mixture = scripted_lpdf_mixture([-1.0, -1.0], [-1.0, -1.0])
    estimator = RecordingEstimator()

    if by_keyword:
        result = estimator.fit(X=X, mixture=mixture, tolerance=0.5, groups="g")
    else:
        result = estimator.fit(X, mixture, 0.5, groups="g")

    assert result is mixture
    assert len(estimator.calls) == 1
    call_X, call_mixture, tolerance, groups = estimator.calls[0]
    assert call_X is X
    assert call_mixture is mixture
    assert (tolerance, groups) == (0.5, "g")


def test_checked_fit_keeps_the_signature_and_docstring_of_the_subclass() -> None:
    def reference(
        self, X: ArrayLike, mixture: MixtureModel, tolerance: float = 1e-3, *, groups: Any = None
    ) -> MixtureModel:
        """Record the call."""

        return mixture

    assert inspect.signature(RecordingEstimator.fit) == inspect.signature(reference)
    assert RecordingEstimator.fit.__doc__ == "Record the call."
    assert RecordingEstimator.fit.__name__ == "fit"


@pytest.mark.parametrize("estimator_class", [InheritingEstimator, OverridingEstimator])
def test_subclass_of_an_estimator_checks_the_start(estimator_class: type[RecordingEstimator]) -> None:
    estimator = estimator_class()

    with pytest.raises(ValueError, match="not covered"):
        estimator.fit(UNCOVERED_X, uncovered_start())

    assert estimator.calls == []


@pytest.mark.parametrize("estimator_class", [InheritingEstimator, OverridingEstimator])
def test_subclass_of_an_estimator_with_a_valid_start_reaches_the_fit_once(
    estimator_class: type[RecordingEstimator],
) -> None:
    mixture = scripted_lpdf_mixture([-1.0, -1.0], [-1.0, -1.0])
    estimator = estimator_class()

    result = estimator.fit(np.array([0.0, 1.0]), mixture)

    assert result is mixture
    assert len(estimator.calls) == 1


def test_abstract_fit_stays_abstract_and_its_implementation_checks_the_start() -> None:
    with pytest.raises(TypeError, match="abstract"):
        AbstractEstimator()  # type: ignore[abstract]

    estimator = ConcreteEstimator()

    with pytest.raises(ValueError, match="not covered"):
        estimator.fit(UNCOVERED_X, uncovered_start())

    assert estimator.calls == 0
