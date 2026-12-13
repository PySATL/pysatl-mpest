"""Unit tests for the template method of ``InformationCriterion``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.information_criteria import InformationCriterion, InformationCriterionError
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.estimator_data import exponential, normal
from tests.mocks.distributions import ScriptedLpdfDistribution

type Value = Callable[[UnivariateFloatArray, MixtureModel], float]


class ScriptedCriterion(InformationCriterion):
    """Criterion whose ``_score`` is scripted by the test and records its calls."""

    def __init__(self, value: Value) -> None:
        self._value = value
        self.calls: list[tuple[UnivariateFloatArray, MixtureModel]] = []

    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        self.calls.append((X, mixture))
        return self._value(X, mixture)


def two_exponentials() -> MixtureModel:
    """A mixture of two exponential components, which is zero for negative points."""

    return MixtureModel([exponential(1.0), exponential(2.0)])


def scripted_mixture(lpdf_values: ArrayLike) -> MixtureModel:
    """A one-component mixture whose component has the given log-densities."""

    return MixtureModel([cast(ParametricFamilyDistribution, ScriptedLpdfDistribution(lpdf_values))])


class TestInput:
    """Checks and conversion of the sample and the mixture before ``_score``."""

    def test_passes_a_read_only_float64_copy_of_the_sample(self) -> None:
        mixture = MixtureModel([normal(0.0, 1.0)])
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        criterion.score([1, 2, 3], mixture)

        received_X, received_mixture = criterion.calls[0]
        assert received_X.dtype == np.float64
        assert received_X.shape == (3,)
        np.testing.assert_array_equal(received_X, [1.0, 2.0, 3.0])
        assert not received_X.flags.writeable
        assert received_mixture is mixture

    def test_does_not_modify_the_callers_array(self) -> None:
        sample = np.array([1.0, 2.0, 3.0])
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        criterion.score(sample, MixtureModel([normal(0.0, 1.0)]))

        received_X, _ = criterion.calls[0]
        assert received_X is not sample
        assert sample.flags.writeable

    @pytest.mark.parametrize(
        ("sample", "match"),
        [
            pytest.param(
                [[1.0], [2.0], [3.0]],
                r"X must be one-dimensional, got an array of shape \(3, 1\)",
                id="column",
            ),
            pytest.param(1.0, r"X must be one-dimensional, got an array of shape \(\)", id="scalar"),
        ],
    )
    def test_rejects_sample_that_is_not_one_dimensional(self, sample: ArrayLike, match: str) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        with pytest.raises(ValueError, match=match):
            criterion.score(sample, MixtureModel([normal(0.0, 1.0)]))

        assert criterion.calls == []

    def test_rejects_empty_sample(self) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        with pytest.raises(ValueError, match="^X must not be empty"):
            criterion.score([], MixtureModel([normal(0.0, 1.0)]))

        assert criterion.calls == []

    @pytest.mark.parametrize(
        "bad_value",
        [
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="positive-infinity"),
            pytest.param(-np.inf, id="negative-infinity"),
        ],
    )
    def test_rejects_non_finite_sample_values(self, bad_value: float) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        with pytest.raises(ValueError, match="^X must contain only finite values"):
            criterion.score([1.0, bad_value, 3.0], MixtureModel([normal(0.0, 1.0)]))

        assert criterion.calls == []

    @pytest.mark.parametrize(
        ("mixture", "match"),
        [
            pytest.param(
                [normal(0.0, 1.0)],
                r"^mixture must be a MixtureModel, got list\.$",
                id="list-of-components",
            ),
            pytest.param(
                normal(0.0, 1.0),
                r"^mixture must be a MixtureModel, got ",
                id="single-component",
            ),
        ],
    )
    def test_rejects_mixture_that_is_not_a_mixture_model(self, mixture: object, match: str) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: 0.0)

        with pytest.raises(TypeError, match=match):
            criterion.score([1.0, 2.0], cast(MixtureModel, mixture))

        assert criterion.calls == []


class TestValue:
    """The value returned by ``_score`` and the errors it raises."""

    def test_returns_value_of_score_as_float(self) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: np.float64(12.5))

        result = criterion.score([1.0, 2.0], MixtureModel([normal(0.0, 1.0)]))

        assert result == 12.5  # noqa: PLR2004
        assert type(result) is float

    def test_error_of_score_passes_through_as_same_object(self) -> None:
        error = InformationCriterionError("boom")

        def failing(X: UnivariateFloatArray, mixture: MixtureModel) -> float:
            raise error

        criterion = ScriptedCriterion(failing)

        with pytest.raises(InformationCriterionError) as info:
            criterion.score([1.0, 2.0], MixtureModel([normal(0.0, 1.0)]))

        assert info.value is error


class TestNonFiniteValue:
    """Reporting of a value of ``_score`` that is not finite."""

    @pytest.mark.parametrize(
        ("value", "text"),
        [
            pytest.param(-np.inf, "-inf", id="negative-infinity"),
            pytest.param(np.inf, "inf", id="positive-infinity"),
            pytest.param(np.nan, "nan", id="nan"),
        ],
    )
    def test_non_finite_value_is_error_not_value_error(self, value: float, text: str) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: value)

        with pytest.raises(
            InformationCriterionError, match=rf"^The value of the criterion on the sample is {text}\.$"
        ) as info:
            criterion.score([0.0, 1.0], MixtureModel([normal(0.0, 1.0)]))

        assert not isinstance(info.value, ValueError)

    def test_reports_points_outside_the_support(self) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: -2 * mixture.loglikelihood(X))
        X = [-1.0, 5.0, 6.0, 8.0]

        with pytest.raises(
            InformationCriterionError,
            match=r"^The value of the criterion on the sample is inf\. 1 of 4 sample points are not covered "
            r"by any component, for example -1\.0\.$",
        ):
            criterion.score(X, two_exponentials())

    def test_message_contains_at_most_three_example_points(self) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: -2 * mixture.loglikelihood(X))
        X = [-1.0, 2.0, -3.4, -7.0, 1.0, -8.0]

        with pytest.raises(InformationCriterionError) as info:
            criterion.score(X, two_exponentials())

        assert str(info.value).endswith(
            "4 of 6 sample points are not covered by any component, for example -1.0, -3.4, -7.0."
        )
        assert "-8.0" not in str(info.value)

    @pytest.mark.parametrize(
        "bad_log_density",
        [
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="positive-infinity"),
        ],
    )
    def test_reports_points_with_undefined_density(self, bad_log_density: float) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: np.nan)
        mixture = scripted_mixture([bad_log_density, -1.0, -1.0])

        with pytest.raises(
            InformationCriterionError,
            match=r"^The value of the criterion on the sample is nan\. The density of the mixture is undefined "
            r"at 1 of 3 sample points, for example 10\.0\.$",
        ) as info:
            criterion.score([10.0, 0.0, 1.0], mixture)

        assert "not covered" not in str(info.value)

    @pytest.mark.filterwarnings("error")
    def test_reports_degenerate_component_without_numpy_warnings(self) -> None:
        criterion = ScriptedCriterion(lambda X, mixture: -2 * mixture.loglikelihood(X))
        mixture = MixtureModel([normal(0.0, 1e-170)])

        with pytest.raises(InformationCriterionError) as info:
            criterion.score([0.0, 1.0], mixture)

        assert "not covered" in str(info.value)
        assert "undefined" in str(info.value)
