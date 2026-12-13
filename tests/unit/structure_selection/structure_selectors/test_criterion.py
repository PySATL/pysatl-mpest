"""Unit tests of the selector ``CriterionStructureSelector`` of the structure by an information criterion."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import re
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution
from pysatl_core.types import FamilyName
from pysatl_mpest import structure_selection
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import InformationCriterion, InformationCriterionError
from pysatl_mpest.initializers import InitializationError
from pysatl_mpest.structure_selection import (
    ComponentCountResult,
    ComponentCountSelector,
    CriterionStructureSelector,
    StructureSelectionError,
)
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.estimator_data import exponential, normal, parameters, uniform
from tests.helpers.families import family
from tests.mocks.estimators import RecordingEstimator
from tests.mocks.initializers import ScriptedInitializer

NORMAL = FamilyName.NORMAL
EXPONENTIAL = FamilyName.EXPONENTIAL
UNIFORM = FamilyName.CONTINUOUS_UNIFORM
SAMPLE = np.linspace(0.5, 9.5, 19)
LONG_SAMPLE = np.linspace(0.5, 9.5, 128)  # at least as many points as the families of 101 candidates
PACKAGE_DIR = Path(structure_selection.__file__).parent


class ScriptedCriterion(InformationCriterion):
    """Criterion whose value is given by the test; records the calls."""

    def __init__(self, value: Callable[[MixtureModel], float]) -> None:
        self._value = value
        self.calls: list[tuple[UnivariateFloatArray, MixtureModel]] = []

    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        self.calls.append((X, mixture))
        return self._value(mixture)


class ScriptedCountSelector(ComponentCountSelector[ComponentCountResult]):
    """Count selector that returns a given ``k`` or raises a given error; records the samples and generators."""

    def __init__(self, k: int, error: Exception | None = None) -> None:
        super().__init__(10)
        self._k = k
        self._error = error
        self.calls: list[tuple[UnivariateFloatArray, np.random.Generator]] = []

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
        self.calls.append((X, rng))
        if self._error is not None:
            raise self._error
        return ComponentCountResult(k=self._k, mixture=None)


def _component(component_family: ParametricFamily) -> ParametricFamilyDistribution:
    name = str(component_family.name)
    if name == "Normal":
        return normal(0.0, 1.0)
    if name == "Exponential":
        return exponential(1.0)
    return uniform(0.0, 10.0)


def _build(X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator) -> MixtureModel:
    return MixtureModel([_component(component_family) for component_family in families])


def _zero(mixture: MixtureModel) -> float:
    return 0.0


def _pool(*names: FamilyName) -> frozenset[ParametricFamily]:
    return frozenset(family(name) for name in names)


def _names_of(families: Sequence[ParametricFamily]) -> tuple[str, ...]:
    return tuple(str(component_family.name) for component_family in families)


def _names(mixture: MixtureModel) -> tuple[str, ...]:
    return tuple(str(component.family_name) for component in mixture.components)


def _make(**overrides: Any) -> CriterionStructureSelector:
    arguments: dict[str, Any] = {
        "criterion": ScriptedCriterion(_zero),
        "pool": _pool(NORMAL, EXPONENTIAL),
        "max_components": 2,
        "initializer": ScriptedInitializer(_build),
    }
    return CriterionStructureSelector(**(arguments | overrides))


class TestCreation:
    def test_stores_roles_as_passed(self) -> None:
        criterion = ScriptedCriterion(_zero)
        initializer = ScriptedInitializer(_build)
        estimator = RecordingEstimator()
        count_selector = ScriptedCountSelector(k=1)
        fit_kwargs = {"tolerance": 0.5}

        selector = CriterionStructureSelector(
            criterion,
            _pool(NORMAL, EXPONENTIAL),
            3,
            initializer,
            min_components=2,
            count_selector=count_selector,
            estimator=estimator,
            fit_kwargs=fit_kwargs,
        )

        assert selector.criterion is criterion
        assert selector.initializer is initializer
        assert selector.estimator is estimator
        assert selector.count_selector is count_selector
        assert selector.fit_kwargs is fit_kwargs

    def test_stores_pool_as_frozenset_equal_to_passed(self) -> None:
        pool = {family(NORMAL), family(EXPONENTIAL)}

        selector = _make(pool=pool)

        assert isinstance(selector.pool, frozenset)
        assert selector.pool == frozenset(pool)

    def test_stores_bounds_with_min_components_as_int(self) -> None:
        selector = _make(min_components=np.int64(2), max_components=np.int64(3))

        assert type(selector.min_components) is int
        assert selector.min_components == 2  # noqa: PLR2004
        assert selector.max_components == 3  # noqa: PLR2004

    def test_accepts_min_components_equal_to_max_components(self) -> None:
        selector = _make(min_components=2, max_components=2)

        assert selector.min_components == selector.max_components == 2  # noqa: PLR2004

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            pytest.param({"criterion": "BIC"}, "criterion must be an InformationCriterion, got str", id="criterion"),
            pytest.param({"pool": [family(NORMAL)]}, "pool must be a set of families, got list", id="pool-not-set"),
            pytest.param({"pool": {"Normal"}}, "pool must contain only families, got str", id="pool-not-family"),
            pytest.param(
                {"count_selector": object()},
                "count_selector must be a ComponentCountSelector or None, got object",
                id="count",
            ),
            pytest.param({"initializer": object()}, "initializer must be an Initializer, got object", id="initializer"),
            pytest.param({"estimator": object()}, "estimator must be a BaseEstimator", id="estimator"),
            pytest.param(
                {"estimator": RecordingEstimator(), "fit_kwargs": {"unknown": 1}},
                "fit_kwargs do not match",
                id="fit-kwargs-signature",
            ),
        ],
    )
    def test_rejects_wrong_type_with_type_error(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(TypeError, match=match):
            _make(**overrides)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            pytest.param({"pool": frozenset()}, "pool must not be empty", id="empty-pool"),
            pytest.param(
                {"pool": {family(NORMAL).view(mu=0.0)}},
                "pool must contain only registered families; Normal is a view",
                id="view-in-pool",
            ),
            pytest.param({"min_components": 0}, "min_components must be a positive integer", id="zero"),
            pytest.param({"min_components": True}, "min_components must be a positive integer", id="bool"),
            pytest.param(
                {"min_components": 3, "max_components": 2},
                "min_components = 3 is greater than max_components = 2",
                id="min-above-max",
            ),
            pytest.param({"fit_kwargs": {"tolerance": 0.5}}, "fit_kwargs require an estimator", id="kwargs-alone"),
        ],
    )
    def test_rejects_wrong_value_with_value_error(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match="^" + re.escape(match)):
            _make(**overrides)


class TestCandidates:
    @pytest.mark.parametrize(
        ("names", "min_components", "max_components", "expected"),
        [
            pytest.param(
                (NORMAL,),
                1,
                3,
                [("Normal",), ("Normal", "Normal"), ("Normal", "Normal", "Normal")],
                id="one-family",
            ),
            pytest.param(
                (NORMAL, EXPONENTIAL),
                1,
                3,
                [
                    ("Exponential",),
                    ("Normal",),
                    ("Exponential", "Exponential"),
                    ("Exponential", "Normal"),
                    ("Normal", "Normal"),
                    ("Exponential", "Exponential", "Exponential"),
                    ("Exponential", "Exponential", "Normal"),
                    ("Exponential", "Normal", "Normal"),
                    ("Normal", "Normal", "Normal"),
                ],
                id="two-families",
            ),
            pytest.param(
                (NORMAL, EXPONENTIAL, UNIFORM),
                2,
                2,
                [
                    ("ContinuousUniform", "ContinuousUniform"),
                    ("ContinuousUniform", "Exponential"),
                    ("ContinuousUniform", "Normal"),
                    ("Exponential", "Exponential"),
                    ("Exponential", "Normal"),
                    ("Normal", "Normal"),
                ],
                id="three-families-size-two",
            ),
        ],
    )
    def test_fits_every_multiset_in_enumeration_order(
        self,
        names: tuple[FamilyName, ...],
        min_components: int,
        max_components: int,
        expected: list[tuple[str, ...]],
    ) -> None:
        initializer = ScriptedInitializer(_build)
        selector = _make(
            pool=_pool(*names),
            min_components=min_components,
            max_components=max_components,
            initializer=initializer,
        )

        selector.rank(SAMPLE, random_state=0)

        assert [_names_of(families) for _, families, _ in initializer.calls] == expected

    def test_candidate_families_are_tuples_in_name_order(self) -> None:
        selector = _make(pool=_pool(NORMAL, EXPONENTIAL), max_components=2, min_components=2)

        ranking = selector.rank(SAMPLE, random_state=0)

        for candidate in ranking.candidates:
            assert isinstance(candidate.families, tuple)
            assert candidate.families == tuple(sorted(candidate.families, key=lambda item: str(item.name)))

    def test_warns_before_first_fit_when_more_than_100_candidates(self) -> None:
        seen_at_first_fit: list[int] = []

        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            if not seen_at_first_fit:
                seen_at_first_fit.append(len(recorded))
            return _build(X, families, rng)

        selector = _make(pool=_pool(NORMAL), max_components=101, initializer=ScriptedInitializer(build))
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            selector.rank(LONG_SAMPLE, random_state=0)

        (warning,) = [item for item in recorded if "candidates" in str(item.message)]
        assert warning.category is UserWarning
        assert "101 candidates" in str(warning.message)
        assert not Path(warning.filename).is_relative_to(PACKAGE_DIR)
        assert seen_at_first_fit == [1]

    def test_does_not_warn_up_to_100_candidates(self) -> None:
        selector = _make(pool=_pool(NORMAL), max_components=100)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ranking = selector.rank(LONG_SAMPLE, random_state=0)

        assert len(ranking.candidates) == 100  # noqa: PLR2004


class TestFitting:
    def test_without_estimator_keeps_the_mixture_of_initializer(self) -> None:
        built: list[MixtureModel] = []

        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            mixture = _build(X, families, rng)
            built.append(mixture)
            return mixture

        selector = _make(pool=_pool(NORMAL), max_components=1, initializer=ScriptedInitializer(build))

        ranking = selector.rank(SAMPLE, random_state=0)

        assert ranking.best.mixture is built[0]

    def test_with_estimator_refines_start_with_fit_kwargs(self) -> None:
        built: list[MixtureModel] = []
        refined: list[MixtureModel] = []

        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            mixture = _build(X, families, rng)
            built.append(mixture)
            return mixture

        def refine(mixture: MixtureModel) -> MixtureModel:
            result = MixtureModel(list(mixture.components))
            refined.append(result)
            return result

        estimator = RecordingEstimator(result=refine)
        selector = _make(
            pool=_pool(NORMAL),
            max_components=1,
            initializer=ScriptedInitializer(build),
            estimator=estimator,
            fit_kwargs={"tolerance": 0.5},
        )

        ranking = selector.rank(SAMPLE, random_state=0)

        ((_, start, kwargs),) = estimator.calls
        assert start is built[0]
        assert kwargs["tolerance"] == 0.5  # noqa: PLR2004
        assert ranking.best.mixture is refined[0]

    def test_scores_fitted_mixture_on_the_sample(self) -> None:
        criterion = ScriptedCriterion(lambda mixture: 2.5)
        selector = _make(criterion=criterion, pool=_pool(NORMAL), max_components=1)

        ranking = selector.rank(SAMPLE, random_state=0)

        assert ranking.best.score == 2.5  # noqa: PLR2004
        ((received_X, received_mixture),) = criterion.calls
        np.testing.assert_array_equal(received_X, SAMPLE)
        assert received_mixture is ranking.best.mixture

    @pytest.mark.parametrize(
        ("where", "error"),
        [
            pytest.param("initializer", InitializationError("start failed"), id="initializer"),
            pytest.param("criterion", InformationCriterionError("value failed"), id="criterion"),
        ],
    )
    def test_drops_candidate_whose_fit_or_score_fails_with_expected_error(self, where: str, error: Exception) -> None:
        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            if where == "initializer" and "Exponential" in _names_of(families):
                raise error
            return _build(X, families, rng)

        def value(mixture: MixtureModel) -> float:
            if where == "criterion" and "Exponential" in _names(mixture):
                raise error
            return 0.0

        selector = _make(
            criterion=ScriptedCriterion(value),
            pool=_pool(NORMAL, EXPONENTIAL),
            max_components=2,
            initializer=ScriptedInitializer(build),
        )

        ranking = selector.rank(SAMPLE, random_state=0)

        assert [_names_of(candidate.families) for candidate in ranking.candidates] == [
            ("Normal",),
            ("Normal", "Normal"),
        ]

    @pytest.mark.parametrize(
        ("where", "error"),
        [
            pytest.param("initializer", RuntimeError("initializer failure"), id="initializer"),
            pytest.param("criterion", ValueError("criterion failure"), id="criterion"),
        ],
    )
    def test_other_errors_pass_through_unchanged(self, where: str, error: Exception) -> None:
        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            if where == "initializer":
                raise error
            return _build(X, families, rng)

        def value(mixture: MixtureModel) -> float:
            if where == "criterion":
                raise error
            return 0.0

        selector = _make(
            criterion=ScriptedCriterion(value),
            pool=_pool(NORMAL),
            max_components=1,
            initializer=ScriptedInitializer(build),
        )

        with pytest.raises(type(error)) as info:
            selector.rank(SAMPLE, random_state=0)

        assert info.value is error

    def test_raises_when_no_candidate_is_fitted(self) -> None:
        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            raise InitializationError(f"start failed for {_names_of(families)}")

        selector = _make(pool=_pool(NORMAL, EXPONENTIAL), max_components=2, initializer=ScriptedInitializer(build))

        with pytest.raises(StructureSelectionError, match="None of the 5 candidates was fitted") as info:
            selector.rank(SAMPLE, random_state=0)

        assert isinstance(info.value.__cause__, InitializationError)
        assert str(info.value.__cause__) == "start failed for ('Normal', 'Normal')"


class TestRanking:
    def test_orders_candidates_by_ascending_score_and_select_returns_best(self) -> None:
        scores = {
            ("Exponential",): 3.0,
            ("Normal",): 1.0,
            ("Exponential", "Exponential"): 5.0,
            ("Exponential", "Normal"): 2.0,
            ("Normal", "Normal"): 4.0,
        }
        selector = _make(criterion=ScriptedCriterion(lambda mixture: scores[_names(mixture)]))

        ranking = selector.rank(SAMPLE, random_state=0)
        best = selector.select(SAMPLE, random_state=0)

        assert [_names_of(candidate.families) for candidate in ranking.candidates] == [
            ("Normal",),
            ("Exponential", "Normal"),
            ("Exponential",),
            ("Normal", "Normal"),
            ("Exponential", "Exponential"),
        ]
        assert [candidate.score for candidate in ranking.candidates] == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _names_of(best.families) == _names_of(ranking.best.families) == ("Normal",)
        assert best.score == ranking.best.score == 1.0

    def test_tie_by_value_goes_to_fewer_components(self) -> None:
        selector = _make(pool=_pool(NORMAL, EXPONENTIAL), max_components=2)

        ranking = selector.rank(SAMPLE, random_state=0)

        names = [_names_of(candidate.families) for candidate in ranking.candidates]
        assert [candidate.k for candidate in ranking.candidates] == sorted(
            candidate.k for candidate in ranking.candidates
        )
        assert names.index(("Normal",)) < names.index(("Exponential", "Exponential"))

    def test_tie_by_value_and_k_goes_to_fewer_free_parameters(self) -> None:
        selector = _make(pool=_pool(UNIFORM, EXPONENTIAL), max_components=1)

        ranking = selector.rank(SAMPLE, random_state=0)

        assert [_names_of(candidate.families) for candidate in ranking.candidates] == [
            ("Exponential",),
            ("ContinuousUniform",),
        ]

    def test_tie_by_value_k_and_parameters_goes_to_family_names_order(self) -> None:
        selector = _make(pool=_pool(NORMAL, UNIFORM), max_components=1)

        ranking = selector.rank(SAMPLE, random_state=0)

        assert [_names_of(candidate.families) for candidate in ranking.candidates] == [
            ("ContinuousUniform",),
            ("Normal",),
        ]


class TestGenerators:
    def test_candidate_gets_child_of_the_seed_by_its_number(self) -> None:
        states: list[dict[str, Any]] = []

        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            states.append(rng.bit_generator.state)
            return _build(X, families, rng)

        selector = _make(initializer=ScriptedInitializer(build), pool=_pool(NORMAL, EXPONENTIAL), max_components=2)

        selector.rank(SAMPLE, random_state=7)

        children = np.random.default_rng(7).spawn(5)
        assert states == [child.bit_generator.state for child in children]

    def test_count_selector_gets_first_child_and_candidates_the_following(self) -> None:
        states: list[dict[str, Any]] = []

        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            states.append(rng.bit_generator.state)
            return _build(X, families, rng)

        count_selector = ScriptedCountSelector(k=2)
        selector = _make(
            initializer=ScriptedInitializer(build),
            pool=_pool(NORMAL, EXPONENTIAL),
            min_components=1,
            max_components=3,
            count_selector=count_selector,
        )

        selector.rank(SAMPLE, random_state=7)

        expected = np.random.default_rng(7)
        first = expected.spawn(1)[0]
        rest = expected.spawn(3)
        ((_, count_rng),) = count_selector.calls
        assert count_rng.bit_generator.state == first.bit_generator.state
        assert states == [child.bit_generator.state for child in rest]

    def test_one_integer_seed_reproduces_the_ranking(self) -> None:
        def build(
            X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
        ) -> MixtureModel:
            return MixtureModel([normal(float(rng.random()), 1.0) for _ in families])

        selector = _make(
            criterion=ScriptedCriterion(lambda mixture: parameters(mixture)[0]["mu"]),
            pool=_pool(NORMAL),
            max_components=2,
            initializer=ScriptedInitializer(build),
        )

        def summary(seed: int) -> list[tuple[tuple[str, ...], float]]:
            ranking = selector.rank(SAMPLE, random_state=seed)
            return [(_names_of(candidate.families), candidate.score) for candidate in ranking.candidates]

        assert summary(7) == summary(7)
        assert summary(7) != summary(8)


class TestTwoStage:
    def test_fits_only_candidates_of_the_chosen_size(self) -> None:
        initializer = ScriptedInitializer(_build)
        selector = _make(
            initializer=initializer,
            pool=_pool(NORMAL, EXPONENTIAL),
            min_components=1,
            max_components=3,
            count_selector=ScriptedCountSelector(k=2),
        )

        ranking = selector.rank(SAMPLE, random_state=0)

        assert [_names_of(families) for _, families, _ in initializer.calls] == [
            ("Exponential", "Exponential"),
            ("Exponential", "Normal"),
            ("Normal", "Normal"),
        ]
        assert all(candidate.k == 2 for candidate in ranking.candidates)  # noqa: PLR2004

    @pytest.mark.parametrize("k", [pytest.param(2, id="min-components"), pytest.param(3, id="max-components")])
    def test_accepts_chosen_size_at_the_bounds_of_the_range(self, k: int) -> None:
        initializer = ScriptedInitializer(_build)
        selector = _make(
            initializer=initializer,
            pool=_pool(NORMAL),
            min_components=2,
            max_components=3,
            count_selector=ScriptedCountSelector(k=k),
        )

        ranking = selector.rank(SAMPLE, random_state=0)

        assert [len(families) for _, families, _ in initializer.calls] == [k]
        assert ranking.best.k == k

    def test_count_selector_gets_the_checked_sample(self) -> None:
        count_selector = ScriptedCountSelector(k=2)
        selector = _make(count_selector=count_selector)

        selector.rank(SAMPLE, random_state=0)

        ((received, _),) = count_selector.calls
        np.testing.assert_array_equal(received, SAMPLE)

    @pytest.mark.parametrize("k", [pytest.param(1, id="below"), pytest.param(4, id="above")])
    def test_rejects_chosen_size_outside_the_range_before_fitting(self, k: int) -> None:
        initializer = ScriptedInitializer(_build)
        selector = _make(
            initializer=initializer,
            min_components=2,
            max_components=3,
            count_selector=ScriptedCountSelector(k=k),
        )

        with pytest.raises(StructureSelectionError, match=re.escape("outside [2, 3]")):
            selector.rank(SAMPLE, random_state=0)

        assert initializer.calls == []

    def test_count_selector_error_passes_through_unchanged(self) -> None:
        error = StructureSelectionError("count failure")
        selector = _make(count_selector=ScriptedCountSelector(k=2, error=error))

        with pytest.raises(StructureSelectionError) as info:
            selector.rank(SAMPLE, random_state=0)

        assert info.value is error
