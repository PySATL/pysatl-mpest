"""Integration tests for the standalone EM estimator."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from pysatl_core.types import FamilyName
from pysatl_mpest import estimators
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.core import _components as cc
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import (
    Breakpointer,
    LikelihoodBreakpointer,
    PriorThresholdPruner,
    Pruner,
    StepBreakpointer,
)
from pysatl_mpest.optimizers import ScipyNelderMead

from tests.helpers.estimator_data import (
    PRUNING_THRESHOLD,
    TRUE_WEIGHTS,
    exponential,
    fitted_arrays,
    normal,
    parameters,
    sample_with_atom,
    sample_with_inner_atom,
    stray_start,
    uniform,
    width_bound,
)
from tests.helpers.families import family
from tests.helpers.reference_em import reference_em


def em_for(
    iterations: int,
    pruners: Sequence[Pruner] | None = None,
    tolerance: float | None = None,
) -> EM:
    """An EM that runs exactly ``iterations`` iterations, or fewer if the likelihood stops changing."""

    breakpointers: list[Breakpointer] = [StepBreakpointer(iterations)]
    if tolerance is not None:
        breakpointers.append(LikelihoodBreakpointer(tolerance))
    return EM(breakpointers=breakpointers, pruners=pruners or [], optimizer=ScipyNelderMead())


def test_em_is_publicly_exported() -> None:
    assert "EM" in estimators.__all__
    assert estimators.EM is EM


class TestFitting:
    @pytest.mark.parametrize("iterations", [1, 5, 25])
    def test_reproduces_the_reference_em_iteration_by_iteration(
        self, X: NDArray[np.float64], start: MixtureModel, iterations: int
    ) -> None:
        fitted = em_for(iterations).fit(X, start)

        for actual, expected in zip(fitted_arrays(fitted), reference_em(X, start, iterations), strict=True):
            assert_allclose(actual, expected, rtol=1e-9)

    def test_keeps_a_parameter_fixed_through_a_view(self, X: NDArray[np.float64]) -> None:
        fixed = family(FamilyName.NORMAL).view(mu=0.0)(sigma=2.0)
        start = MixtureModel([fixed, normal(4.0, 2.0)], weights=[0.5, 0.5])
        parameters_before = parameters(start)
        weights_before = np.array(start.weights)

        fitted = em_for(25).fit(X, start)

        assert cc.fixed_parameters(fitted[0]) == {"mu": 0.0}
        assert cc.all_parameters(fitted[0])["mu"] == 0.0
        expected = reference_em(X, start, 25, fixed_mu=(True, False))
        for actual, reference in zip(fitted_arrays(fitted), expected, strict=True):
            assert_allclose(actual, reference, rtol=1e-9)
        assert parameters(start) == parameters_before
        assert_allclose(start.weights, weights_before)

    def test_estimates_do_not_depend_on_the_units_of_the_data(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        scale = 1e-5
        scaled_start = MixtureModel(
            [normal(1e-5, 2e-5), normal(4e-5, 2e-5)],
            weights=[0.5, 0.5],
        )

        fitted = em_for(200).fit(X, start)
        scaled_fitted = em_for(200).fit(X * scale, scaled_start)

        mu, sigma, weights = fitted_arrays(fitted)
        scaled_mu, scaled_sigma, scaled_weights = fitted_arrays(scaled_fitted)
        assert_allclose(scaled_mu / scale, mu, rtol=1e-6)
        assert_allclose(scaled_sigma / scale, sigma, rtol=1e-6)
        assert_allclose(scaled_weights, weights, rtol=1e-6)


class TestStartValidation:
    def test_rejects_exponential_components_that_do_not_cover_negative_points(self) -> None:
        rng = np.random.default_rng(42)
        X = np.concatenate([rng.normal(-3, 1, 300), rng.exponential(1.0, 300)])
        start = MixtureModel([exponential(1.0), exponential(0.5)], weights=[0.5, 0.5])
        m = np.count_nonzero(X < 0)

        with pytest.raises(
            ValueError,
            match=(
                rf"^{m} of 600 sample points are not covered by any component of the starting mixture, "
                r"for example "
            ),
        ):
            em_for(100, tolerance=1e-6).fit(X, start)


class TestHistory:
    def test_records_every_n_iterations(self, X: NDArray[np.float64], start: MixtureModel) -> None:
        em = em_for(5)

        em.fit(X, start, once_in_iterations=2)

        assert [record.iteration for record in em.history] == [0, 2, 4]


class TestStopping:
    def test_likelihood_breakpointer_stops_before_the_step_limit(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        em = em_for(500, tolerance=1e-6)

        em.fit(X, start)

        assert 1 < len(em.history) < 500  # noqa: PLR2004


class TestNumericalOptimization:
    def test_with_numerical_strategy_matches_the_analytical_one(
        self, X: NDArray[np.float64], start: MixtureModel
    ) -> None:
        mean_var = family(FamilyName.NORMAL)(parametrization_name="meanVar", mu=1.0, var=4.0)
        numerical_start = MixtureModel([mean_var, start[1]], weights=[0.5, 0.5])
        iterations = 15

        numerical = em_for(iterations).fit(X, numerical_start)
        analytical = em_for(iterations).fit(X, start)

        numerical_params, analytical_params = parameters(numerical), parameters(analytical)
        assert numerical[0].parametrization_name == "meanVar"
        assert numerical_params[0]["mu"] == pytest.approx(analytical_params[0]["mu"], abs=5e-3)
        assert numerical_params[0]["var"] == pytest.approx(analytical_params[0]["sigma"] ** 2, rel=5e-3)
        assert numerical_params[1] == pytest.approx(analytical_params[1], rel=5e-3)
        assert_allclose(numerical.weights, analytical.weights, atol=5e-3)

    def test_keeps_a_uniform_component_on_an_atom_not_narrower_than_the_width_bound(self) -> None:
        X = sample_with_atom()
        start = MixtureModel([normal(0.0, 1.0), uniform(4.0, 6.0)], weights=[0.5, 0.5])

        fitted = em_for(5).fit(X, start)

        assert cc.interquartile_width(fitted[1]) >= width_bound(X)


class TestWidthBound:
    def test_keeps_every_component_not_narrower_than_the_coefficient(self) -> None:
        X = sample_with_inner_atom()
        std = float(np.std(X))
        start = MixtureModel([normal(0.0, 1.0), normal(2.0, 0.5), normal(5.0, 1.0)], weights=[0.55, 0.1, 0.35])
        em = EM(
            breakpointers=[StepBreakpointer(100)],
            pruners=[],
            optimizer=ScipyNelderMead(),
            min_relative_width=0.1,
        )

        fitted = em.fit(X, start)

        widths = [cc.interquartile_width(component) for component in fitted]
        assert all(width >= 0.1 * std * (1 - 1e-9) for width in widths)

    def test_default_bound_lets_a_component_collapse_onto_the_atom(self) -> None:
        X = sample_with_inner_atom()
        std = float(np.std(X))
        start = MixtureModel([normal(0.0, 1.0), normal(2.0, 0.5), normal(5.0, 1.0)], weights=[0.55, 0.1, 0.35])

        fitted = em_for(100).fit(X, start)

        widths = [cc.interquartile_width(component) for component in fitted]
        assert min(widths) < 0.1 * std


class TestPruning:
    def test_removes_a_component_with_a_negligible_weight(self, X: NDArray[np.float64]) -> None:
        em = em_for(15, pruners=[PriorThresholdPruner(PRUNING_THRESHOLD)])

        fitted = em.fit(X, stray_start((1,)))

        mu, sigma, weights = fitted_arrays(fitted)
        assert fitted.n_components == 2  # noqa: PLR2004
        assert_allclose(mu, [0.0, 6.0], atol=0.15)
        assert_allclose(sigma, [1.0, 1.5], atol=0.15)
        assert_allclose(weights, TRUE_WEIGHTS, atol=0.03)
