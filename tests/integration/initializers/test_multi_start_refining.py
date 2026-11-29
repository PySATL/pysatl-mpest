"""Integration tests of ``MultiStartRefiningInitializer`` with real initializers and estimators."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.estimators import ECM, ECME, EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.initializers import (
    ClusterInitializer,
    MultiStartInitializer,
    MultiStartRefiningInitializer,
    RandomCentersPartitioner,
    RefiningInitializer,
)
from pysatl_mpest.optimizers import ScipyNelderMead
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.families import family


def example_sample() -> UnivariateFloatArray:
    """A sample from two normal components and one exponential component."""

    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(-8, 1, 200), rng.normal(-3, 0.7, 200), rng.exponential(2, 300)])


def normal_family() -> ParametricFamily:
    """The registered normal family."""

    return family(FamilyName.NORMAL)


def exponential_family() -> ParametricFamily:
    """The registered exponential family."""

    return family(FamilyName.EXPONENTIAL)


def example_families() -> list[ParametricFamily]:
    """Families of the components of the example sample."""

    return [normal_family(), normal_family(), exponential_family()]


def exponential_then_two_normal_families() -> list[ParametricFamily]:
    """One exponential family followed by two normal families."""

    return [exponential_family(), normal_family(), normal_family()]


def normal_groups(families: Sequence[ParametricFamily]) -> dict[str, Any]:
    """ECM parameter groups that split ``sigma`` and ``mu`` of every normal component."""

    return {
        "parameter_groups": {
            j: [{"sigma"}, {"mu"}]
            for j, component_family in enumerate(families)
            if component_family.name == FamilyName.NORMAL
        }
    }


def make_em3() -> EM:
    """An EM estimator that runs three iterations."""

    return EM([StepBreakpointer(3)], [], ScipyNelderMead())


def make_ecm3() -> ECM:
    """An ECM estimator that runs three iterations."""

    return ECM([StepBreakpointer(3)], [], ScipyNelderMead())


def make_ecme3() -> ECME:
    """An ECME estimator that runs three iterations."""

    return ECME([StepBreakpointer(3)], [], ScipyNelderMead())


@pytest.mark.parametrize(
    ("make_estimator", "fit_kwargs"),
    [
        pytest.param(make_em3, None, id="em"),
        pytest.param(
            make_ecm3,
            {"parameter_groups": {0: [{"sigma"}, {"mu"}]}},
            id="ecm-parameter-groups",
        ),
        pytest.param(make_ecme3, None, id="ecme"),
    ],
)
@pytest.mark.filterwarnings(r"ignore:\d+ of \d+ runs failed:RuntimeWarning")
def test_matches_manual_nesting(
    make_estimator: Callable[[], EM | ECM | ECME], fit_kwargs: dict[str, Any] | None
) -> None:
    X = example_sample()
    families = example_families()

    facade = MultiStartRefiningInitializer(
        ClusterInitializer(RandomCentersPartitioner()), make_estimator(), 4, fit_kwargs=fit_kwargs
    )
    manual = MultiStartInitializer(
        RefiningInitializer(ClusterInitializer(RandomCentersPartitioner()), make_estimator(), fit_kwargs=fit_kwargs),
        4,
    )

    result = facade.initialize(X, families, random_state=42)
    expected = manual.initialize(X, families, random_state=42)

    assert result == expected


@pytest.mark.filterwarnings(r"ignore:\d+ of \d+ runs failed:RuntimeWarning")
def test_one_facade_serves_two_family_lists() -> None:
    X = example_sample()
    facade = MultiStartRefiningInitializer(
        ClusterInitializer(RandomCentersPartitioner()), make_ecm3(), 4, fit_kwargs=normal_groups
    )

    for families in (example_families(), exponential_then_two_normal_families()):
        result = facade.initialize(X, families, random_state=42)
        manual = MultiStartInitializer(
            RefiningInitializer(ClusterInitializer(RandomCentersPartitioner()), make_ecm3(), fit_kwargs=normal_groups),
            4,
        )
        expected = manual.initialize(X, families, random_state=42)

        assert result == expected
