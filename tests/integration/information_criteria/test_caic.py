"""Integration tests of ``CAIC`` with real mixtures and components."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import CAIC

from tests.helpers.information_criteria import (
    fixed_sigma_mixture,
    normal_exponential_mixture,
    single_exponential_mixture,
)


@pytest.mark.parametrize(
    ("make_mixture", "n_free_parameters", "sample_size"),
    [
        pytest.param(normal_exponential_mixture, 4, 500, id="normal_exponential-500"),
        pytest.param(normal_exponential_mixture, 4, 1000, id="normal_exponential-1000"),
        pytest.param(fixed_sigma_mixture, 3, 500, id="fixed_sigma"),
        pytest.param(single_exponential_mixture, 1, 500, id="single_exponential"),
    ],
)
def test_value_is_minus_twice_loglikelihood_plus_free_parameters_times_log_size_plus_one(
    make_mixture: Callable[[], MixtureModel], n_free_parameters: int, sample_size: int
) -> None:
    mixture = make_mixture()
    X = mixture.generate(sample_size, random_state=np.random.default_rng(42))

    assert mixture.n_free_parameters == n_free_parameters
    assert len(X) == sample_size
    expected = -2 * mixture.loglikelihood(X) + n_free_parameters * (np.log(sample_size) + 1)
    assert CAIC().score(X, mixture) == pytest.approx(expected, rel=1e-12)
