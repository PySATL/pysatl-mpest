"""Unit tests for ``MultiStartRefiningInitializer`` with scripted roles."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import BaseEstimator
from pysatl_mpest.initializers.exceptions import InitializationError
from pysatl_mpest.initializers.multi_start_refining import MultiStartRefiningInitializer
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.estimator_data import normal as normal_component
from tests.helpers.families import family
from tests.mocks.estimators import RecordingEstimator
from tests.mocks.initializers import ScriptedInitializer

X_INPUT = [0.0, 0.0]


def normal_family() -> ParametricFamily:
    """The registered normal family."""

    return family(FamilyName.NORMAL)


def two_normal_families() -> list[ParametricFamily]:
    """Two references to the normal family."""

    return [normal_family()] * 2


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
    n_init: int | np.integer = 3,
    fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None = None,
) -> MultiStartRefiningInitializer:
    """A facade with default test roles."""

    return MultiStartRefiningInitializer(
        nested if nested is not None else scripted_result(start_mixture()),
        estimator if estimator is not None else RecordingEstimator(),
        n_init,
        fit_kwargs=fit_kwargs,
    )


def fullmatch(text: str) -> str:
    """Regex that matches the whole text literally."""

    return f"^{re.escape(text)}$"


def same_state(first: np.random.Generator, second: np.random.Generator) -> bool:
    """Whether two generators have the same bit-generator state."""

    return bool(first.bit_generator.state == second.bit_generator.state)


class TestConstruction:
    """Storage, copying and validation of the constructor arguments."""

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(3, id="python-int"),
            pytest.param(np.int64(3), id="numpy-int"),
        ],
    )
    def test_stores_roles_count_and_default_fit_kwargs(self, value: object) -> None:
        nested = scripted_result(start_mixture())
        estimator = RecordingEstimator()

        initializer = MultiStartRefiningInitializer(nested, estimator, value)

        assert initializer.initializer is nested
        assert initializer.estimator is estimator
        assert initializer.n_init == 3  # noqa: PLR2004
        assert type(initializer.n_init) is int
        assert initializer.fit_kwargs == {}
        assert type(initializer.fit_kwargs) is dict

    def test_copies_mapping_fit_kwargs(self) -> None:
        user_kwargs = {"tolerance": 0.5}

        initializer = multi_start_refining(fit_kwargs=user_kwargs)

        assert initializer.fit_kwargs == {"tolerance": 0.5}
        assert type(initializer.fit_kwargs) is dict
        assert initializer.fit_kwargs is not user_kwargs

    def test_stores_fit_kwargs_function_as_same_object(self) -> None:
        def make_fit_kwargs(families: Sequence[ParametricFamily]) -> Mapping[str, Any]:
            return {}

        initializer = multi_start_refining(fit_kwargs=make_fit_kwargs)

        assert initializer.fit_kwargs is make_fit_kwargs

    @pytest.mark.parametrize(
        ("make_initializer", "make_estimator", "fit_kwargs", "expected"),
        [
            pytest.param(
                lambda: "initializer",
                lambda: RecordingEstimator(),
                None,
                "initializer must be an Initializer, got str.",
                id="initializer",
            ),
            pytest.param(
                lambda: scripted_result(start_mixture()),
                lambda: "estimator",
                None,
                "estimator must be a BaseEstimator, got str.",
                id="estimator",
            ),
            pytest.param(
                lambda: scripted_result(start_mixture()),
                lambda: RecordingEstimator(),
                5,
                "fit_kwargs must be a mapping, a callable or None, got int.",
                id="fit-kwargs",
            ),
        ],
    )
    def test_rejects_role_of_wrong_type(
        self,
        make_initializer: Callable[[], object],
        make_estimator: Callable[[], object],
        fit_kwargs: object,
        expected: str,
    ) -> None:
        with pytest.raises(TypeError, match=fullmatch(expected)):
            MultiStartRefiningInitializer(make_initializer(), make_estimator(), 3, fit_kwargs=fit_kwargs)

    def test_rejects_fit_kwargs_not_matching_fit_signature(self) -> None:
        with pytest.raises(
            TypeError, match=r"^fit_kwargs do not match the signature of RecordingEstimator\.fit: .*\.$"
        ) as exc_info:
            multi_start_refining(fit_kwargs={"tol": 0.5})

        error = exc_info.value
        expected = f"fit_kwargs do not match the signature of RecordingEstimator.fit: {error.__cause__!s}."
        assert str(error) == expected
        assert type(error.__cause__) is TypeError

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(2.5, id="float"),
            pytest.param(True, id="boolean"),
            pytest.param(None, id="none"),
        ],
    )
    def test_rejects_invalid_count(self, value: object) -> None:
        expected = f"n_init must be a positive integer, got {value!r}."

        with pytest.raises(ValueError, match=fullmatch(expected)):
            MultiStartRefiningInitializer(scripted_result(start_mixture()), RecordingEstimator(), value)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("initializer", id="initializer"),
            pytest.param("estimator", id="estimator"),
            pytest.param("n_init", id="n-init"),
            pytest.param("fit_kwargs", id="fit-kwargs"),
        ],
    )
    def test_attributes_are_read_only(self, name: str) -> None:
        initializer = multi_start_refining(fit_kwargs={"tolerance": 0.5})
        before = getattr(initializer, name)

        with pytest.raises(AttributeError, match=f"'{name}'"):
            setattr(initializer, name, before)

        assert getattr(initializer, name) == before

    def test_creation_calls_no_role(self) -> None:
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


class TestRuns:
    """Refinement of the start of every run and choice of the best refinement."""

    def test_refines_start_of_every_run(self) -> None:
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

    def test_returns_best_refined_mixture_not_best_start(self) -> None:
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

    def test_fit_kwargs_function_is_called_once_per_run_with_families(self) -> None:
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


class TestFailedRuns:
    """Failed refinements, their warnings and errors that stop the multistart."""

    def test_warns_about_run_with_removed_component_and_keeps_best(self) -> None:
        lower = normal_mixture([5.0, 5.0])
        removed = normal_mixture([0.0])
        higher = normal_mixture([0.0, 0.0])
        refined = [lower, removed, higher]
        fit_call_number = 0

        def replace(mixture: MixtureModel) -> MixtureModel:
            nonlocal fit_call_number
            replacement = refined[fit_call_number]
            fit_call_number += 1
            return replacement

        nested = scripted_result(normal_mixture([1.0, 2.0]))
        initializer = multi_start_refining(nested, RecordingEstimator(replace))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = initializer.initialize(X_INPUT, two_normal_families(), random_state=7)

        assert result is higher
        assert len(caught) == 1
        assert caught[0].category is RuntimeWarning
        expected = "1 of 3 runs failed; the last reason: The estimator returned 1 of 2 components."
        assert str(caught[0].message) == expected

    def test_all_runs_with_removed_component_raise(self) -> None:
        nested = scripted_result(normal_mixture([0.0, 1.0]))
        estimator = RecordingEstimator(lambda mixture: mixture.without_component(1))
        initializer = multi_start_refining(nested, estimator, n_init=2)
        expected = "All 2 runs failed; the last reason: The estimator returned 1 of 2 components."

        with pytest.raises(InitializationError, match=fullmatch(expected)) as exc_info:
            initializer.initialize(X_INPUT, two_normal_families(), random_state=7)

        assert type(exc_info.value) is InitializationError
        assert type(exc_info.value.__cause__) is InitializationError

    def test_fit_kwargs_error_stops_runs(self) -> None:
        fit_kwargs_calls = []

        def wrong_fit_kwargs(families: Sequence[ParametricFamily]) -> Any:
            fit_kwargs_calls.append(families)
            return [("tolerance", 0.5)]

        nested = scripted_result(start_mixture())
        estimator = RecordingEstimator()
        initializer = multi_start_refining(nested, estimator, fit_kwargs=wrong_fit_kwargs)
        expected = "fit_kwargs must return a mapping, got list."

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match=fullmatch(expected)):
                initializer.initialize(X_INPUT, [normal_family()], random_state=7)

        assert len(fit_kwargs_calls) == 1
        assert nested.calls == []
        assert estimator.calls == []
        assert caught == []
