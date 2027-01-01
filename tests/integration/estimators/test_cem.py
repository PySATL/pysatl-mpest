"""Integration tests for the CEM estimator."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2027 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_core.types import FamilyName
from pysatl_mpest import estimators
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.core import _components as cc
from pysatl_mpest.estimators import CEM
from pysatl_mpest.estimators.iterative import (
    ExpectationStep,
    LikelihoodBreakpointer,
    MaximizationStep,
    MaximizationStrategy,
    OptimizationBlock,
    Pipeline,
    PriorThresholdPruner,
    Pruner,
    StepBreakpointer,
    WeightsStep,
)
from pysatl_mpest.optimizers import ScipyNelderMead

from tests.helpers.estimator_data import PRUNING_THRESHOLD, exponential, normal, parameters, uniform
from tests.helpers.families import family


def cem_for(iterations: int, pruners: Sequence[Pruner] = ()) -> CEM:
    """A CEM that runs exactly ``iterations`` iterations."""

    return CEM(breakpointers=[StepBreakpointer(iterations)], pruners=pruners, optimizer=ScipyNelderMead())


def classification_loglikelihood(X: NDArray[np.float64], H: NDArray[np.float64], mixture: MixtureModel) -> float:
    """The log-likelihood of the sample together with the labels given by the rows of ``H``."""

    labels = np.argmax(H, axis=1)
    log_joint = mixture.component_lpdf_matrix(X) + mixture.log_weights

    return float(np.sum(log_joint[np.arange(X.size), labels]))


def test_cem_is_publicly_exported() -> None:
    assert "CEM" in estimators.__all__
    assert estimators.CEM is CEM


class TestFitting:
    def test_matches_a_hand_built_pipeline_with_the_hard_e_step(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        blocks = [OptimizationBlock(j, None, MaximizationStrategy.QFUNCTION) for j in range(start.n_components)]
        pipeline = Pipeline(
            [ExpectationStep(is_soft=False), WeightsStep(), MaximizationStep(blocks, ScipyNelderMead())],
            [StepBreakpointer(3)],
        )

        fitted = cem_for(3).fit(X, start)

        expected = pipeline.fit(X, start)
        assert parameters(fitted) == parameters(expected)
        assert_array_equal(fitted.weights, expected.weights)

    def test_estimates_each_component_on_its_own_points(self, X: NDArray[np.float64], start: MixtureModel) -> None:
        labels = np.argmax(start.component_lpdf_matrix(X) + start.log_weights, axis=1)

        fitted = cem_for(1).fit(X, start)

        for j, component_parameters in enumerate(parameters(fitted)):
            points = X[labels == j]
            assert component_parameters["mu"] == pytest.approx(np.mean(points))
            assert component_parameters["sigma"] == pytest.approx(np.std(points))
            assert fitted.weights[j] == pytest.approx(points.size / X.size)

    def test_keeps_a_parameter_fixed_through_a_view(self, X: NDArray[np.float64]) -> None:
        fixed = family(FamilyName.NORMAL).view(mu=0.0)(sigma=2.0)

        fitted = cem_for(5).fit(X, MixtureModel([fixed, normal(4.0, 2.0)], weights=[0.5, 0.5]))

        assert cc.fixed_parameters(fitted[0]) == {"mu": 0.0}
        assert cc.all_parameters(fitted[0])["sigma"] == pytest.approx(1.0, abs=0.15)


class TestIterations:
    def test_responsibilities_assign_every_point_to_one_component(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        cem = cem_for(3)

        cem.fit(X, start)

        for record in cem.history:
            assert record.H is not None
            assert set(np.unique(record.H)) == {0.0, 1.0}
            assert_array_equal(record.H.sum(axis=1), np.ones(X.size))

    def test_classification_likelihood_does_not_decrease(self, X: NDArray[np.float64]) -> None:
        cem = cem_for(10)

        cem.fit(X, MixtureModel([normal(3.0, 2.0), normal(7.0, 2.0)], weights=[0.5, 0.5]))

        values = [classification_loglikelihood(X, record.H, record.mixture) for record in cem.history]
        assert values[-1] > values[0]
        assert np.all(np.diff(values) >= -1e-9 * abs(values[0]))

    def test_likelihood_breakpointer_stops_when_the_partition_repeats(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        cem = CEM(
            breakpointers=[LikelihoodBreakpointer(1e-6), StepBreakpointer(200)],
            pruners=[],
            optimizer=ScipyNelderMead(),
        )

        cem.fit(X, start)

        assert 1 < len(cem.history) < 200  # noqa: PLR2004
        assert_array_equal(cem.history[-1].H, cem.history[-2].H)


class TestEmptyComponent:
    @pytest.mark.parametrize(
        "empty",
        [
            pytest.param(normal(50.0, 1.0), id="normal"),
            pytest.param(exponential(1e-3), id="exponential"),
            pytest.param(uniform(20.0, 30.0), id="uniform"),
        ],
    )
    def test_keeps_its_parameters_and_a_negligible_weight_without_a_pruner(
        self, X: NDArray[np.float64], empty: ParametricFamilyDistribution
    ) -> None:
        start = MixtureModel([normal(0.0, 1.0), normal(6.0, 1.5), empty], weights=[0.4, 0.5, 0.1])

        fitted = cem_for(3).fit(X, start)

        assert fitted.n_components == start.n_components
        assert parameters(fitted)[2] == pytest.approx(cc.all_parameters(empty))
        assert fitted.weights[2] < 1e-20  # noqa: PLR2004
        assert np.isfinite(fitted.loglikelihood(X))

    def test_is_removed_by_a_pruner_without_changing_the_others(self, X: NDArray[np.float64]) -> None:
        others = [normal(0.0, 1.0), normal(6.0, 1.5)]
        start = MixtureModel([others[0], normal(50.0, 1.0), others[1]], weights=[0.4, 0.1, 0.5])

        fitted = cem_for(3, pruners=[PriorThresholdPruner(PRUNING_THRESHOLD)]).fit(X, start)

        without_empty = cem_for(3).fit(X, MixtureModel(others, weights=[4 / 9, 5 / 9]))
        assert fitted.n_components == len(others)
        for actual, expected in zip(parameters(fitted), parameters(without_empty), strict=True):
            assert actual == pytest.approx(expected)
        assert_allclose(fitted.weights, without_empty.weights)
