"""End-to-end scenarios of the number of components by the bootstrap likelihood ratio test (STRUC-11)."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import pytest
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.initializers import ClusterInitializer, KMeansPartitioner, RefiningInitializer
from pysatl_mpest.optimizers import ScipyNelderMead
from pysatl_mpest.structure_selection import BootstrapLRTCountSelector

from tests.helpers.families import family

NORMAL = family(FamilyName.NORMAL)
EXPONENTIAL = family(FamilyName.EXPONENTIAL)


def _selector(component_family: ParametricFamily) -> BootstrapLRTCountSelector:
    initializer = RefiningInitializer(
        ClusterInitializer(KMeansPartitioner()), EM([StepBreakpointer(20)], [], ScipyNelderMead())
    )

    return BootstrapLRTCountSelector(component_family, 4, initializer, n_bootstrap=19)


@pytest.mark.parametrize(
    ("component_family", "parameters"),
    [
        pytest.param(NORMAL, [{"mu": 0.0, "sigma": 1.0}], id="one-normal"),
        pytest.param(NORMAL, [{"mu": 0.0, "sigma": 1.0}, {"mu": 10.0, "sigma": 1.0}], id="two-normals"),
        pytest.param(
            NORMAL,
            [{"mu": -10.0, "sigma": 1.0}, {"mu": 0.0, "sigma": 1.0}, {"mu": 10.0, "sigma": 1.0}],
            id="three-normals",
        ),
        pytest.param(EXPONENTIAL, [{"lambda_": 1.0}, {"lambda_": 0.01}], id="two-exponentials"),
    ],
)
def test_selects_the_number_of_components_of_the_true_mixture(
    component_family: ParametricFamily, parameters: list[dict[str, float]]
) -> None:
    true_mixture = MixtureModel([component_family(**values) for values in parameters])
    X = true_mixture.generate(300, random_state=42)

    result = _selector(component_family).select(X, random_state=42)

    assert result.k == len(parameters)


def test_selected_mixture_is_close_to_the_true_one() -> None:
    means = [0.0, 10.0]
    X = MixtureModel([NORMAL(mu=mu, sigma=1.0) for mu in means]).generate(300, random_state=42)

    mixture = _selector(NORMAL).select(X, random_state=42).mixture

    assert mixture is not None
    assert sorted(component.parameters["mu"] for component in mixture) == pytest.approx(means, abs=0.3)
    assert [component.parameters["sigma"] for component in mixture] == pytest.approx([1.0, 1.0], abs=0.3)


def test_one_seed_reproduces_the_result() -> None:
    X = MixtureModel([NORMAL(mu=0.0, sigma=1.0), NORMAL(mu=10.0, sigma=1.0)]).generate(300, random_state=42)
    selector = _selector(NORMAL)

    first = selector.select(X, random_state=42)
    second = selector.select(X, random_state=42)

    assert first == second
