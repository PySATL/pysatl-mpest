"""Unit tests for the shared registry dispatched by family and parametrization names."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution
from pysatl_core.types import FamilyName
from pysatl_mpest.core import _components
from pysatl_mpest.core._dispatch import (
    DispatchKey,
    FamilyDispatch,
    component_dispatch_key,
    family_dispatch_key,
)

from tests.helpers.families import family

type DispatchArgument = ParametricFamily | ParametricFamilyDistribution

_VALID_PARAMETER_VALUES = {
    "mu": 0.0,
    "sigma": 1.0,
    "var": 1.0,
    "lambda_": 1.0,
    "lower_bound": 0.0,
    "upper_bound": 1.0,
}


@dataclass(frozen=True)
class KeySource:
    """A key function together with a way to build an argument it accepts."""

    key: Callable[[Any], DispatchKey]
    argument: Callable[[ParametricFamily], DispatchArgument]


def _component_of(tested_family: ParametricFamily) -> ParametricFamilyDistribution:
    free_names = _components.family_free_parameter_names(tested_family)
    parameters = {name: _VALID_PARAMETER_VALUES[name] for name in free_names}
    return tested_family.distribution(**parameters)


def _family_itself(tested_family: ParametricFamily) -> ParametricFamily:
    return tested_family


@pytest.fixture(
    params=[
        KeySource(component_dispatch_key, _component_of),
        KeySource(family_dispatch_key, _family_itself),
    ],
    ids=["component", "family"],
)
def source(request: pytest.FixtureRequest) -> KeySource:
    """The source of the dispatch key: a ready component or the family itself."""

    return request.param


@pytest.fixture
def normal() -> ParametricFamily:
    """The Normal family without a view."""

    return family(FamilyName.NORMAL)


@pytest.fixture
def expon() -> ParametricFamily:
    """The Exponential family without a view."""

    return family(FamilyName.EXPONENTIAL)


FAMILY_KEY_CASES: dict[str, tuple[Callable[[], ParametricFamily], tuple[str, str]]] = {
    "normal": (lambda: family(FamilyName.NORMAL), ("Normal", "meanStd")),
    "fixed-mu": (lambda: family(FamilyName.NORMAL).view(mu=0.0), ("Normal", "meanStd")),
    "empty-view": (lambda: family(FamilyName.NORMAL).view(), ("Normal", "meanStd")),
    "meanVar": (
        lambda: family(FamilyName.NORMAL).view(parametrization_name="meanVar"),
        ("Normal", "meanVar"),
    ),
    "meanVar-fixed-mu": (
        lambda: family(FamilyName.NORMAL).view(parametrization_name="meanVar", mu=1.0),
        ("Normal", "meanVar"),
    ),
    "exponential": (lambda: family(FamilyName.EXPONENTIAL), ("Exponential", "rate")),
    "uniform": (lambda: family(FamilyName.CONTINUOUS_UNIFORM), ("ContinuousUniform", "standard")),
}

family_cases = pytest.mark.parametrize(
    "make_family", [factory for factory, _ in FAMILY_KEY_CASES.values()], ids=FAMILY_KEY_CASES.keys()
)
family_key_cases = pytest.mark.parametrize(
    ("make_family", "expected"), FAMILY_KEY_CASES.values(), ids=FAMILY_KEY_CASES.keys()
)

UNREGISTERED_CASES: dict[str, tuple[Callable[[], ParametricFamily], str]] = {
    "other-parametrization": (
        lambda: family(FamilyName.NORMAL).view(parametrization_name="meanVar"),
        "family 'Normal' and parametrization 'meanVar'",
    ),
    "other-family": (
        lambda: family(FamilyName.EXPONENTIAL),
        "family 'Exponential' and parametrization 'rate'",
    ),
}

unregistered_family_cases = pytest.mark.parametrize(
    "make_unregistered", [factory for factory, _ in UNREGISTERED_CASES.values()], ids=UNREGISTERED_CASES.keys()
)
unregistered_cases = pytest.mark.parametrize(
    ("make_unregistered", "message"), UNREGISTERED_CASES.values(), ids=UNREGISTERED_CASES.keys()
)


class TestKeys:
    @family_key_cases
    def test_gives_family_and_parametrization_names(
        self, make_family: Callable[[], ParametricFamily], expected: tuple[str, str]
    ) -> None:
        assert family_dispatch_key(make_family()) == expected

    @family_cases
    def test_component_creation_preserves_family_pair(self, make_family: Callable[[], ParametricFamily]) -> None:
        tested_family = make_family()
        component = _component_of(tested_family)

        assert component_dispatch_key(component) == family_dispatch_key(tested_family)

    def test_takes_parametrization_from_component(self) -> None:
        normal_family = family(FamilyName.NORMAL)
        component = normal_family(parametrization_name="meanVar", mu=0.0, var=1.0)

        assert component_dispatch_key(component) == ("Normal", "meanVar")
        assert family_dispatch_key(normal_family) == ("Normal", "meanStd")


class TestRegister:
    def test_returns_implementation_unchanged(self) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)
        implementation = object()

        assert registry.register("Normal", "meanStd")(implementation) is implementation

    def test_enum_and_string_family_names_are_the_same_key(self, normal: ParametricFamily) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)
        implementation = object()

        registry.register(FamilyName.NORMAL, "meanStd")(implementation)

        assert ("Normal", "meanStd") in registry.registry
        assert registry.dispatch(normal) is implementation

    def test_rejects_duplicate_pair_and_keeps_first(self, normal: ParametricFamily) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)
        first, second = object(), object()
        registry.register("Normal", "meanStd")(first)

        with pytest.raises(ValueError, match="already registered for family 'Normal' and parametrization 'meanStd'"):
            registry.register(FamilyName.NORMAL, "meanStd")(second)

        assert registry.dispatch(normal) is first

    def test_registry_contains_registrations_but_not_default(self) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)
        implementation = object()
        registry.register("Normal", "meanStd")(implementation)

        assert dict(registry.registry) == {("Normal", "meanStd"): implementation}

        with_default: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key, default=object())
        assert dict(with_default.registry) == {}

    def test_registry_is_read_only(self) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)

        with pytest.raises(TypeError, match="does not support item assignment"):
            registry.registry[("Normal", "meanStd")] = object()  # type: ignore[index]

    def test_instances_have_independent_registries(self, normal: ParametricFamily) -> None:
        registry: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)
        registry.register("Normal", "meanStd")(object())
        other: FamilyDispatch[ParametricFamily, object] = FamilyDispatch(family_dispatch_key)

        assert dict(other.registry) == {}
        assert not other.supports(normal)


class TestDispatch:
    def test_returns_implementation_registered_for_argument_pair(
        self, source: KeySource, normal: ParametricFamily
    ) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key)
        implementation = object()
        registry.register("Normal", "meanStd")(implementation)

        assert registry.dispatch(source.argument(normal)) is implementation

    @pytest.mark.parametrize("fixed", [{"mu": 0.0}, {"sigma": 1.0}, {}], ids=["fixed-mu", "fixed-sigma", "empty-view"])
    def test_view_with_fixed_parameters_selects_as_plain_family(
        self, source: KeySource, normal: ParametricFamily, fixed: dict[str, float]
    ) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key)
        implementation = object()
        registry.register("Normal", "meanStd")(implementation)

        assert registry.dispatch(source.argument(normal.view(**fixed))) is implementation

    @pytest.mark.parametrize(
        "view_kwargs",
        [{"parametrization_name": "meanVar"}, {"parametrization_name": "meanVar", "mu": 1.0}],
        ids=["meanVar", "meanVar-fixed-mu"],
    )
    def test_view_in_other_parametrization_selects_by_it(
        self, source: KeySource, normal: ParametricFamily, view_kwargs: dict[str, Any]
    ) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key)
        mean_std, mean_var = object(), object()
        registry.register("Normal", "meanStd")(mean_std)
        registry.register("Normal", "meanVar")(mean_var)
        view = normal.view(**view_kwargs)

        assert registry.dispatch(source.argument(view)) is mean_var
        assert registry.dispatch(source.argument(normal)) is mean_std

    @unregistered_cases
    def test_unregistered_pair_raises_without_default(
        self, source: KeySource, make_unregistered: Callable[[], ParametricFamily], message: str
    ) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key)
        registry.register("Normal", "meanStd")(object())

        with pytest.raises(NotImplementedError, match=message):
            registry.dispatch(source.argument(make_unregistered()))

    @unregistered_family_cases
    def test_unregistered_pair_gets_default(
        self, source: KeySource, make_unregistered: Callable[[], ParametricFamily]
    ) -> None:
        default = object()
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key, default=default)
        registry.register("Normal", "meanStd")(object())

        assert registry.dispatch(source.argument(make_unregistered())) is default

    def test_registered_pair_gets_implementation_not_default(self, source: KeySource, normal: ParametricFamily) -> None:
        default, implementation = object(), object()
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key, default=default)
        registry.register("Normal", "meanStd")(implementation)

        assert registry.dispatch(source.argument(normal)) is implementation


class TestSupports:
    def test_reflects_pair_registration(
        self, source: KeySource, normal: ParametricFamily, expon: ParametricFamily
    ) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key)

        assert not registry.supports(source.argument(normal))

        registry.register("Normal", "meanStd")(object())

        assert registry.supports(source.argument(normal))
        assert registry.supports(source.argument(normal.view(mu=0.0)))
        assert not registry.supports(source.argument(normal.view(parametrization_name="meanVar")))
        assert not registry.supports(source.argument(expon))

    def test_ignores_default(self, source: KeySource, normal: ParametricFamily) -> None:
        registry: FamilyDispatch[DispatchArgument, object] = FamilyDispatch(source.key, default=object())

        assert not registry.supports(source.argument(normal))
