"""Integration tests of ``ICL`` with real mixtures and components."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import BIC, ICL

from tests.helpers.estimator_data import normal
from tests.helpers.information_criteria import normal_exponential_mixture, single_exponential_mixture

SAMPLE_SIZE = 500


def separated_normals_mixture() -> MixtureModel:
    """A mixture ``0.5 N(0, 1) + 0.5 N(20, 1)`` whose components do not overlap."""

    return MixtureModel([normal(0.0, 1.0), normal(20.0, 1.0)], weights=[0.5, 0.5])


def overlapping_normals_mixture() -> MixtureModel:
    """A mixture ``0.5 N(0, 1) + 0.5 N(1, 1)`` whose components overlap strongly."""

    return MixtureModel([normal(0.0, 1.0), normal(1.0, 1.0)], weights=[0.5, 0.5])


def equal_normals_mixture() -> MixtureModel:
    """A mixture ``0.5 N(0, 1) + 0.5 N(0, 1)`` whose components coincide."""

    return MixtureModel([normal(0.0, 1.0), normal(0.0, 1.0)], weights=[0.5, 0.5])


def _posterior(X: np.ndarray, mixture: MixtureModel) -> np.ndarray:
    """Posterior probabilities ``tau`` of the components at the sample points, computed from the joint densities."""

    joint = np.exp(mixture.component_lpdf_matrix(X)) * mixture.weights
    return joint / joint.sum(axis=1, keepdims=True)


def _sample(mixture: MixtureModel) -> np.ndarray:
    """A sample of ``SAMPLE_SIZE`` points from the mixture with a fixed seed."""

    return mixture.generate(SAMPLE_SIZE, random_state=np.random.default_rng(42))


@pytest.mark.parametrize(
    "make_mixture",
    [
        pytest.param(normal_exponential_mixture, id="normal_exponential"),
        pytest.param(overlapping_normals_mixture, id="overlapping_normals"),
        pytest.param(single_exponential_mixture, id="single_exponential"),
    ],
)
def test_hard_value_is_bic_minus_twice_log_posterior_of_most_probable_component(
    make_mixture: Callable[[], MixtureModel],
) -> None:
    mixture = make_mixture()
    X = _sample(mixture)
    tau = _posterior(X, mixture)
    most_probable = tau[np.arange(len(X)), tau.argmax(axis=1)]
    expected = BIC().score(X, mixture) - 2 * np.sum(np.log(most_probable))
    assert ICL().score(X, mixture) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "make_mixture",
    [
        pytest.param(normal_exponential_mixture, id="normal_exponential"),
        pytest.param(overlapping_normals_mixture, id="overlapping_normals"),
        pytest.param(single_exponential_mixture, id="single_exponential"),
    ],
)
def test_soft_value_is_bic_minus_twice_entropy_of_posterior(make_mixture: Callable[[], MixtureModel]) -> None:
    mixture = make_mixture()
    X = _sample(mixture)
    tau = _posterior(X, mixture)
    log_tau = np.log(tau, where=tau > 0, out=np.zeros_like(tau))
    expected = BIC().score(X, mixture) - 2 * np.sum(tau * log_tau)
    assert ICL(is_soft=True).score(X, mixture) == pytest.approx(expected, rel=1e-9)


def test_default_variant_is_hard() -> None:
    mixture = overlapping_normals_mixture()
    X = _sample(mixture)
    assert ICL().is_soft is False
    assert ICL().score(X, mixture) == ICL(is_soft=False).score(X, mixture)


@pytest.mark.parametrize("is_soft", [False, True], ids=["hard", "soft"])
def test_is_close_to_bic_for_well_separated_components(is_soft: bool) -> None:
    mixture = separated_normals_mixture()
    X = _sample(mixture)
    assert ICL(is_soft=is_soft).score(X, mixture) - BIC().score(X, mixture) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("is_soft", [False, True], ids=["hard", "soft"])
def test_is_larger_than_bic_for_overlapping_components(is_soft: bool) -> None:
    mixture = overlapping_normals_mixture()
    X = _sample(mixture)
    assert ICL(is_soft=is_soft).score(X, mixture) > BIC().score(X, mixture) + 100


@pytest.mark.parametrize(
    "make_mixture",
    [
        pytest.param(separated_normals_mixture, id="separated_normals"),
        pytest.param(overlapping_normals_mixture, id="overlapping_normals"),
        pytest.param(normal_exponential_mixture, id="normal_exponential"),
        pytest.param(equal_normals_mixture, id="equal_normals"),
    ],
)
def test_soft_value_is_not_smaller_than_hard(make_mixture: Callable[[], MixtureModel]) -> None:
    mixture = make_mixture()
    X = _sample(mixture)
    soft = ICL(is_soft=True).score(X, mixture)
    hard = ICL().score(X, mixture)
    assert soft >= hard or soft == pytest.approx(hard, rel=1e-12)
