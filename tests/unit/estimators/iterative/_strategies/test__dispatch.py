"""Tests for calling M-step strategies dispatched by family and parametrization."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import cast

import pytest
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_mpest.estimators.iterative._strategies._dispatch import StrategyDispatch

from tests.mocks.distributions import MockContinuousDistribution


def make_component(
    family_name: str = "MockFamily", parametrization_name: str = "MockParam"
) -> ParametricFamilyDistribution:
    mock = MockContinuousDistribution()
    mock.family_name = family_name
    mock.parametrization_name = parametrization_name
    return cast(ParametricFamilyDistribution, mock)


def default_implementation(component: ParametricFamilyDistribution, value: int) -> str:
    """Default implementation."""
    return f"default {value}"


@pytest.fixture
def strategy() -> StrategyDispatch[[int], str]:
    """A fresh strategy dispatch, so that registrations do not leak between tests."""

    return StrategyDispatch(default_implementation, name="strategy", doc="Strategy docstring.")


def test_uses_default_when_nothing_is_registered(strategy: StrategyDispatch[[int], str]) -> None:
    assert strategy(make_component(), 1) == "default 1"


def test_uses_registered_implementation_for_family_and_parametrization(
    strategy: StrategyDispatch[[int], str],
) -> None:
    def registered(component: ParametricFamilyDistribution, value: int) -> str:
        return f"{component.family_name} {value}"

    strategy.register("MockFamily", "MockParam")(registered)

    assert strategy(make_component(), 2) == "MockFamily 2"
    assert strategy(make_component(), value=3) == "MockFamily 3"


def test_other_parametrization_of_registered_family_uses_default(strategy: StrategyDispatch[[int], str]) -> None:
    def registered(component: ParametricFamilyDistribution, value: int) -> str:
        return "registered"

    strategy.register("MockFamily", "MockParam")(registered)

    assert strategy(make_component(parametrization_name="Other"), 4) == "default 4"


def test_has_explicit_name_qualname_and_doc(strategy: StrategyDispatch[[int], str]) -> None:
    assert strategy.__name__ == "strategy"
    assert strategy.__qualname__ == "strategy"
    assert strategy.__doc__ == "Strategy docstring."
    assert not hasattr(strategy, "__wrapped__")
