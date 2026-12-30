"""Integration tests of ``BootstrapLRTCountSelector`` with a real initializer refined by EM."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass

import numpy as np
import pytest
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import PriorThresholdPruner, Pruner, StepBreakpointer
from pysatl_mpest.initializers import (
    ClusterInitializer,
    InitializationError,
    Initializer,
    QuantilePartitioner,
    RefiningInitializer,
)
from pysatl_mpest.optimizers import ScipyNelderMead
from pysatl_mpest.structure_selection import BootstrapLRTCountSelector
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.families import family

NORMAL = family(FamilyName.NORMAL)
N_BOOTSTRAP = 19
SEED = 42


@dataclass
class ManualTest:
    """Test of one component against two, carried out by hand on all bootstrap samples."""

    mixtures: tuple[MixtureModel, MixtureModel]
    n_exceedances: int
    n_failures: int


def _initializer(pruners: list[Pruner]) -> Initializer:
    return RefiningInitializer(
        ClusterInitializer(QuantilePartitioner()), EM([StepBreakpointer(20)], pruners, ScipyNelderMead())
    )


def _overlapping_components() -> UnivariateFloatArray:
    mixture = MixtureModel([NORMAL(mu=0.0, sigma=1.0), NORMAL(mu=2.5, sigma=1.0)])
    return mixture.generate(60, random_state=42)


def _fit_pair(
    X: UnivariateFloatArray, initializer: Initializer, rng: np.random.Generator
) -> tuple[MixtureModel, MixtureModel]:
    return initializer.initialize(X, [NORMAL], rng), initializer.initialize(X, [NORMAL] * 2, rng)


def _statistic(X: UnivariateFloatArray, mixtures: tuple[MixtureModel, MixtureModel]) -> float:
    one, two = mixtures
    return 2 * (two.loglikelihood(X) - one.loglikelihood(X))


def _manual_test(X: UnivariateFloatArray, initializer: Initializer) -> ManualTest:
    rng = np.random.default_rng(SEED)
    mixtures = _fit_pair(X, initializer, rng)
    t = _statistic(X, mixtures)
    statistics: list[float] = []
    n_failures = 0

    for child in rng.spawn(N_BOOTSTRAP):
        fitted = None

        while fitted is None:
            sample = mixtures[0].generate(len(X), random_state=child)

            try:
                fitted = _fit_pair(sample, initializer, child)
            except InitializationError:
                n_failures += 1

        statistics.append(_statistic(sample, fitted))

    return ManualTest(mixtures, int(sum(value >= t for value in statistics)), n_failures)


@pytest.mark.parametrize(
    ("pruners", "has_failures"),
    [
        pytest.param([], False, id="all-fits-succeed"),
        # EM fails on a bootstrap sample when it removes one of the two components.
        pytest.param([PriorThresholdPruner(0.4)], True, id="some-fits-fail"),
    ],
)
def test_decision_changes_at_the_p_value_computed_by_hand(pruners: list[Pruner], has_failures: bool) -> None:
    X = _overlapping_components()
    initializer = _initializer(pruners)
    manual = _manual_test(X, initializer)
    p_value = (1 + manual.n_exceedances) / (N_BOOTSTRAP + 1)
    assert manual.n_exceedances > 0  # otherwise no level below the p-value is allowed
    assert (manual.n_failures > 0) == has_failures

    def select(alpha: float) -> tuple[int, MixtureModel | None]:
        selector = BootstrapLRTCountSelector(NORMAL, 2, initializer, n_bootstrap=N_BOOTSTRAP, alpha=alpha)
        result = selector.select(X, random_state=SEED)

        return result.k, result.mixture

    assert select(p_value) == (2, manual.mixtures[1])
    assert select(np.nextafter(p_value, 0.0)) == (1, manual.mixtures[0])
