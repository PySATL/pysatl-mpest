"""Integration tests of ``AIC`` with real mixtures and components."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import AIC, InformationCriterionError

from tests.helpers.estimator_data import exponential, normal
from tests.helpers.families import family


def _mixture_normal_exponential() -> MixtureModel:
    return MixtureModel([normal(0.0, 1.0), exponential(1.0)], weights=[0.6, 0.4])


def _mixture_fixed_sigma() -> MixtureModel:
    fixed_sigma_normal = family(FamilyName.NORMAL).view(sigma=1.0)(mu=0.0)
    return MixtureModel([fixed_sigma_normal, exponential(1.0)], weights=[0.6, 0.4])


def _mixture_single_exponential() -> MixtureModel:
    return MixtureModel([exponential(2.0)])


@pytest.mark.parametrize(
    ("make_mixture", "n_free_parameters"),
    [
        pytest.param(_mixture_normal_exponential, 4, id="normal_exponential"),
        pytest.param(_mixture_fixed_sigma, 3, id="fixed_sigma"),
        pytest.param(_mixture_single_exponential, 1, id="single_exponential"),
    ],
)
def test_value_is_minus_twice_loglikelihood_plus_twice_free_parameters(
    make_mixture: Callable[[], MixtureModel], n_free_parameters: int
) -> None:
    mixture = make_mixture()
    X = mixture.generate(500, random_state=np.random.default_rng(42))

    assert mixture.n_free_parameters == n_free_parameters
    expected = -2 * mixture.loglikelihood(X) + 2 * n_free_parameters
    assert AIC().score(X, mixture) == pytest.approx(expected, rel=1e-12)


def test_point_outside_the_support_is_information_criterion_error() -> None:
    mixture = MixtureModel([exponential(1.0), exponential(2.0)], weights=[0.5, 0.5])
    X = np.array([-1.0, 5.0, 6.0, 8.0])

    with pytest.raises(
        InformationCriterionError,
        match=r"^The value of the criterion on the sample is inf\. 1 of 4 sample points are not covered by any "
        r"component, for example -1\.0\.$",
    ):
        AIC().score(X, mixture)
