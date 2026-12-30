"""Unit tests for ``MultiStartRefiningInitializer`` with scripted roles."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import BaseEstimator
from pysatl_mpest.initializers.multi_start_refining import MultiStartRefiningInitializer
from pysatl_mpest.typings import IntScalar, UnivariateFloatArray

from tests.helpers.estimator_data import normal as normal_component
from tests.helpers.families import family
from tests.mocks.estimators import RecordingEstimator
from tests.mocks.initializers import ScriptedInitializer

X_INPUT = [0.0, 0.0]


def normal_family() -> ParametricFamily:
    """The registered normal family."""

    return family(FamilyName.NORMAL)


def normal_mixture(mus: Sequence[float]) -> MixtureModel:
    """A normal mixture with unit standard deviations."""

    return MixtureModel([normal_component(mu, 1.0) for mu in mus])


def start_mixture() -> MixtureModel:
    """The default one-component start."""

    return normal_mixture([0.0])


def scripted_result(mixture: MixtureModel) -> ScriptedInitializer:
    """A nested initializer that always returns the mixture."""

    def build(X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator) -> MixtureModel:
        return mixture

    return ScriptedInitializer(build)


def scripted_sequence(mixtures: Sequence[MixtureModel]) -> ScriptedInitializer:
    """A nested initializer that returns mixtures in the order of its calls."""

    call_number = 0

    def build(X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator) -> MixtureModel:
        nonlocal call_number
        mixture = mixtures[call_number]
        call_number += 1
        return mixture

    return ScriptedInitializer(build)


def multi_start_refining(
    nested: ScriptedInitializer | None = None,
    estimator: BaseEstimator | None = None,
    n_init: IntScalar = 3,
    fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None = None,
) -> MultiStartRefiningInitializer:
    """A facade with default test roles."""

    return MultiStartRefiningInitializer(
        nested if nested is not None else scripted_result(start_mixture()),
        estimator if estimator is not None else RecordingEstimator(),
        n_init,
        fit_kwargs=fit_kwargs,
    )


def same_state(first: np.random.Generator, second: np.random.Generator) -> bool:
    """Whether two generators have the same bit-generator state."""

    return bool(first.bit_generator.state == second.bit_generator.state)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(3, id="python-int"),
        pytest.param(np.int64(3), id="numpy-int"),
    ],
)
def test_stores_roles_count_and_default_fit_kwargs(value: object) -> None:
    nested = scripted_result(start_mixture())
    estimator = RecordingEstimator()

    initializer = MultiStartRefiningInitializer(nested, estimator, value)

    assert initializer.initializer is nested
    assert initializer.estimator is estimator
    assert initializer.n_init == 3  # noqa: PLR2004
    assert type(initializer.n_init) is int
    assert initializer.fit_kwargs == {}
    assert type(initializer.fit_kwargs) is dict


def test_stores_fit_kwargs_function_as_same_object() -> None:
    def make_fit_kwargs(families: Sequence[ParametricFamily]) -> Mapping[str, Any]:
        return {}

    initializer = multi_start_refining(fit_kwargs=make_fit_kwargs)

    assert initializer.fit_kwargs is make_fit_kwargs


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("initializer", id="initializer"),
        pytest.param("estimator", id="estimator"),
        pytest.param("n_init", id="n-init"),
        pytest.param("fit_kwargs", id="fit-kwargs"),
    ],
)
def test_attributes_are_read_only(name: str) -> None:
    initializer = multi_start_refining(fit_kwargs={"tolerance": 0.5})
    before = getattr(initializer, name)

    with pytest.raises(AttributeError, match=f"'{name}'"):
        setattr(initializer, name, before)

    assert getattr(initializer, name) == before


def test_creation_calls_no_role() -> None:
    families_seen = []

    def make_fit_kwargs(families: Sequence[ParametricFamily]) -> Mapping[str, Any]:
        families_seen.append(families)
        return {}

    nested = scripted_result(start_mixture())
    estimator = RecordingEstimator()

    multi_start_refining(nested, estimator, fit_kwargs=make_fit_kwargs)

    assert nested.calls == []
    assert estimator.calls == []
    assert families_seen == []


def test_refines_start_of_every_run() -> None:
    starts = [normal_mixture([float(i)]) for i in range(3)]
    nested = scripted_sequence(starts)
    estimator = RecordingEstimator()
    initializer = multi_start_refining(nested, estimator)

    initializer.initialize(X_INPUT, [normal_family()], random_state=7)

    assert len(nested.calls) == 3  # noqa: PLR2004
    assert len(estimator.calls) == 3  # noqa: PLR2004
    reference = np.random.default_rng(7).spawn(3)
    for i, (nested_call, fit_call) in enumerate(zip(nested.calls, estimator.calls, strict=True)):
        assert fit_call[1] is starts[i]
        assert same_state(nested_call[2], reference[i])


def test_returns_best_refined_mixture_not_best_start() -> None:
    starts = [normal_mixture([0.0]), normal_mixture([1.0]), normal_mixture([2.0])]
    refined = [normal_mixture([2.0]), normal_mixture([1.0]), normal_mixture([0.0])]
    fit_call_number = 0

    def replace(mixture: MixtureModel) -> MixtureModel:
        nonlocal fit_call_number
        replacement = refined[fit_call_number]
        fit_call_number += 1
        return replacement

    initializer = multi_start_refining(scripted_sequence(starts), RecordingEstimator(replace))

    result = initializer.initialize(X_INPUT, [normal_family()], random_state=7)

    assert result is refined[2]


def test_fit_kwargs_function_is_called_once_per_run_with_families() -> None:
    family_calls: list[Sequence[ParametricFamily]] = []
    returned: list[dict[str, Any]] = []

    def make_fit_kwargs(families: Sequence[ParametricFamily]) -> Mapping[str, Any]:
        family_calls.append(families)
        fit_kwargs: dict[str, Any] = {"tolerance": float(len(family_calls)), "groups": len(family_calls)}
        returned.append(fit_kwargs)
        return fit_kwargs

    estimator = RecordingEstimator()
    initializer = multi_start_refining(estimator=estimator, fit_kwargs=make_fit_kwargs)
    families = [normal_family()]

    initializer.initialize(X_INPUT, families, random_state=7)

    assert len(family_calls) == 3  # noqa: PLR2004
    assert len(estimator.calls) == 3  # noqa: PLR2004
    for received in family_calls:
        assert type(received) is tuple
        assert len(received) == len(families)
        for received_family, expected_family in zip(received, families, strict=True):
            assert received_family is expected_family
    assert [options for _, _, options in estimator.calls] == returned
