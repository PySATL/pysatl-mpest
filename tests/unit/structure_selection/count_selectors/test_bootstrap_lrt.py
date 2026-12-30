"""Unit tests of the selector ``BootstrapLRTCountSelector`` of the number of components by the bootstrap LRT."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pysatl_core.distributions.support import ContinuousSupport
from pysatl_core.families import ParametricFamily
from pysatl_core.types import FamilyName, UnivariateContinuous
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.initializers import InitializationError
from pysatl_mpest.structure_selection import (
    BootstrapLRTCountSelector,
    ComponentCountResult,
    StructureSelectionError,
)
from pysatl_mpest.typings import UnivariateFloatArray

from tests.helpers.estimator_data import normal
from tests.helpers.families import family
from tests.mocks.initializers import ScriptedInitializer

NORMAL = family(FamilyName.NORMAL)
SAMPLE = np.linspace(0.0, 1.0, 7)

N_BOOTSTRAP = 19  # with alpha = 0.05 one bootstrap statistic that reaches T is enough to keep k
T = 4.0
BELOW = 1.0
ABOVE = 9.0


@dataclass
class Failure:
    """Outcome of a bootstrap sample: the fit of ``n_components`` components to it raises ``error``."""

    n_components: int
    error: Exception = field(default_factory=lambda: InitializationError("bootstrap fit failed"))


@dataclass
class BootstrapSample:
    """Record of one generated sample: its source, its scripted outcome and the fits to it."""

    source: MixtureModel
    values: UnivariateFloatArray
    outcome: float | Failure
    fitted_sizes: list[int] = field(default_factory=list)
    draws: list[float] = field(default_factory=list)


class Script:
    """Script of the likelihood ratio statistics that the selector observes.

    ``statistics[k]`` is the statistic of the test of ``k`` components on ``SAMPLE``, and ``bootstrap[k]`` gives the
    outcomes of the samples generated in this test, in the order of generation. A test that asks for more samples than
    it has outcomes fails with ``AssertionError``.
    """

    # The statistic is twice a difference of log-likelihoods, so the script gives every fitted mixture a number as its
    # log-likelihood. On SAMPLE the log-likelihood grows by statistics[k] / 2 from k to k + 1 components. A bootstrap
    # sample is recognized by its values: the mixture that generates it takes the next outcome of its test, and the fits
    # to these values with k and k + 1 components get log-likelihoods that differ by half of this outcome.

    def __init__(
        self,
        statistics: Mapping[int, float],
        bootstrap: Mapping[int, Sequence[float | Failure]] | None = None,
        sample_errors: Mapping[int, Exception] | None = None,
    ) -> None:
        self._statistics = statistics
        self._outcomes: dict[int, Iterator[float | Failure]] = {k: iter(v) for k, v in (bootstrap or {}).items()}
        self._sample_errors = sample_errors or {}
        self.initializer = ScriptedInitializer(self._build)
        self.sample_fits: list[MixtureModel] = []
        self.sample_draws: list[float] = []
        self.bootstrap_samples: list[BootstrapSample] = []

    def select(self, random_state: int = 0, **overrides: Any) -> ComponentCountResult:
        """Run the selector with the scripted initializer; by default the last test is the last scripted one."""

        arguments: dict[str, Any] = {
            "max_components": max(self._statistics, default=0) + 1,
            "n_bootstrap": N_BOOTSTRAP,
            "alpha": 0.05,
        }
        selector = BootstrapLRTCountSelector(NORMAL, initializer=self.initializer, **(arguments | overrides))

        return selector.select(SAMPLE, random_state=random_state)

    def generate(self, source: MixtureModel, size: int, rng: np.random.Generator) -> UnivariateFloatArray:
        """Return a random sample and bind the next outcome of the test of ``source`` to it."""

        outcome = next(self._outcomes[source.n_components], None)
        assert outcome is not None, f"unexpected bootstrap sample in the test of {source.n_components} components"

        values = rng.random(size)
        self.bootstrap_samples.append(BootstrapSample(source, values, outcome))

        return values

    def _build(
        self, X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
    ) -> MixtureModel:
        k = len(families)

        if np.array_equal(X, SAMPLE):
            if k in self._sample_errors:
                raise self._sample_errors[k]

            gain = sum(value / 2 for tested_k, value in self._statistics.items() if tested_k < k)
            mixture = ScriptedMixture(self, X, k, -100.0 + gain)
            self.sample_fits.append(mixture)
            self.sample_draws.append(rng.random())

            return mixture

        (record,) = [record for record in self.bootstrap_samples if np.array_equal(record.values, X)]
        record.fitted_sizes.append(k)
        record.draws.append(rng.random())

        if isinstance(record.outcome, Failure):
            if record.outcome.n_components == k:
                raise record.outcome.error
            return ScriptedMixture(self, X, k, -50.0)

        gain = {0: 0.0, 1: record.outcome / 2}[k - record.source.n_components]

        return ScriptedMixture(self, X, k, -50.0 + gain)


class ScriptedMixture(MixtureModel):
    """Mixture with a scripted log-likelihood on the sample it was fitted to; its samples come from the script."""

    def __init__(self, script: Script, sample: UnivariateFloatArray, n_components: int, loglikelihood: float) -> None:
        super().__init__([normal(0.0, 1.0)] * n_components)
        self._script = script
        self._sample = sample
        self._loglikelihood = loglikelihood

    def loglikelihood(self, X: Any) -> float:
        np.testing.assert_array_equal(X, self._sample, err_msg="the mixture was fitted to another sample")
        return self._loglikelihood

    def generate(self, size: Any = None, random_state: Any = None) -> Any:
        return self._script.generate(self, size, random_state)


def _fitted_sizes(script: Script) -> list[int]:
    return [mixture.n_components for mixture in script.sample_fits]


def _unregistered_family() -> ParametricFamily:
    return ParametricFamily(
        name="Unregistered",
        distr_type=UnivariateContinuous,
        distr_parametrizations=["base"],
        distr_characteristics={},
        support_by_parametrization=lambda _: ContinuousSupport(),
    )


def _make(**overrides: Any) -> BootstrapLRTCountSelector:
    arguments: dict[str, Any] = {
        "family": NORMAL,
        "max_components": 3,
        "initializer": Script({}).initializer,
    }

    return BootstrapLRTCountSelector(**(arguments | overrides))


class TestCreation:
    def test_stores_family_and_initializer_as_passed(self) -> None:
        initializer = Script({}).initializer

        selector = BootstrapLRTCountSelector(NORMAL, 3, initializer)

        assert selector.family is NORMAL
        assert selector.initializer is initializer

    def test_has_documented_defaults(self) -> None:
        selector = _make()

        assert (selector.n_bootstrap, selector.alpha, selector.min_components) == (199, 0.05, 1)

    def test_stores_numpy_scalars_as_python_numbers(self) -> None:
        selector = _make(
            max_components=np.int64(4), n_bootstrap=np.int32(99), alpha=np.float64(0.25), min_components=np.int64(2)
        )

        stored = (selector.max_components, selector.n_bootstrap, selector.alpha, selector.min_components)
        assert stored == (4, 99, 0.25, 2)
        assert [type(value) for value in stored] == [int, int, float, int]

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            pytest.param({"family": "Normal"}, "family must be a ParametricFamily, got str", id="family"),
            pytest.param({"initializer": object()}, "initializer must be an Initializer, got object", id="initializer"),
            pytest.param({"alpha": "0.05"}, "alpha must be a number, got str", id="alpha-string"),
            pytest.param({"alpha": None}, "alpha must be a number, got NoneType", id="alpha-none"),
            pytest.param({"alpha": True}, "alpha must be a number, got bool", id="alpha-bool"),
        ],
    )
    def test_rejects_wrong_type_with_type_error(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(TypeError, match="^" + re.escape(match)):
            _make(**overrides)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            pytest.param({"family": NORMAL.view(mu=0.0)}, "family must be a registered family", id="view"),
            pytest.param({"family": _unregistered_family()}, "family must be a registered family", id="unregistered"),
            pytest.param({"min_components": 0}, "min_components must be a positive integer", id="min-zero"),
            pytest.param(
                {"min_components": 4, "max_components": 3},
                "min_components = 4 is greater than max_components = 3",
                id="min-above-max",
            ),
            pytest.param({"n_bootstrap": 0}, "n_bootstrap must be a positive integer, got 0", id="bootstrap-zero"),
            pytest.param({"n_bootstrap": True}, "n_bootstrap must be a positive integer", id="bootstrap-bool"),
            pytest.param({"n_bootstrap": 19.0}, "n_bootstrap must be a positive integer", id="bootstrap-float"),
            pytest.param({"alpha": 0}, "alpha must be between 0 and 1, got 0", id="alpha-zero"),
            pytest.param({"alpha": 1}, "alpha must be between 0 and 1, got 1", id="alpha-one"),
            pytest.param({"alpha": float("nan")}, "alpha must be between 0 and 1, got nan", id="alpha-nan"),
        ],
    )
    def test_rejects_wrong_value_with_value_error(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match="^" + re.escape(match)):
            _make(**overrides)

    @pytest.mark.parametrize(
        ("n_bootstrap", "alpha"),
        [pytest.param(19, 0.05, id="19-samples"), pytest.param(1, 0.5, id="one-sample")],
    )
    def test_accepts_alpha_equal_to_the_smallest_p_value(self, n_bootstrap: int, alpha: float) -> None:
        selector = _make(n_bootstrap=n_bootstrap, alpha=alpha)

        assert (selector.n_bootstrap, selector.alpha) == (n_bootstrap, alpha)

    def test_rejects_alpha_below_the_smallest_p_value(self) -> None:
        with pytest.raises(ValueError, match="never rejects with n_bootstrap = 18 and alpha = 0.05"):
            _make(n_bootstrap=18, alpha=0.05)


class TestDecision:
    @pytest.mark.parametrize(
        ("alpha", "t", "statistics", "expected_k"),
        [
            pytest.param(0.05, T, [BELOW] * 19, 2, id="p-value-equal-to-alpha"),
            pytest.param(0.05, T, [BELOW] * 18 + [ABOVE], 1, id="p-value-counts-the-sample-itself"),
            pytest.param(0.05, T, [BELOW] * 18 + [T], 1, id="equal-statistic-counts"),
            pytest.param(0.1, T, [ABOVE] + [BELOW] * 18, 2, id="exceedances-within-alpha"),
            pytest.param(0.1, T, [ABOVE] + [BELOW] * 17 + [ABOVE], 1, id="exceedances-above-alpha"),
            pytest.param(0.099, T, [ABOVE] + [BELOW] * 18, 1, id="p-value-just-above-alpha"),
            pytest.param(0.05, -1.0, [-2.0] * 19, 2, id="negative-statistics-below"),
            pytest.param(0.05, -1.0, [-2.0] * 18 + [-0.5], 1, id="negative-statistic-above"),
        ],
    )
    def test_rejects_when_p_value_is_at_most_alpha(
        self, alpha: float, t: float, statistics: list[float], expected_k: int
    ) -> None:
        script = Script({1: t}, {1: statistics})

        assert script.select(alpha=alpha).k == expected_k

    def test_stops_when_p_value_is_certain_to_exceed_alpha(self) -> None:
        # With alpha = 0.1 the second exceedance makes the p-value at least 3 / 20.
        script = Script({1: T}, {1: [BELOW, ABOVE, BELOW, ABOVE] + [BELOW] * 15})

        result = script.select(alpha=0.1)

        assert result.k == 1
        assert len(script.bootstrap_samples) == 4  # noqa: PLR2004


@given(
    t=st.integers(-3, 3),
    statistics=st.lists(st.integers(-3, 3), min_size=9, max_size=9),
    alpha_tenths=st.integers(1, 9),
)
def test_early_stop_keeps_the_decision_of_all_samples(t: int, statistics: list[int], alpha_tenths: int) -> None:
    script = Script({1: t}, {1: statistics})
    p_value_tenths = 1 + sum(statistic >= t for statistic in statistics)

    result = script.select(n_bootstrap=9, alpha=alpha_tenths / 10)

    assert result.k == (2 if p_value_tenths <= alpha_tenths else 1)


class TestSequence:
    @pytest.mark.parametrize(
        ("n_rejected", "expected_k", "expected_fits"),
        [
            pytest.param(0, 1, [1, 2], id="first-not-rejected"),
            pytest.param(2, 3, [1, 2, 3, 4], id="third-not-rejected"),
            pytest.param(3, 4, [1, 2, 3, 4], id="all-rejected"),
        ],
    )
    def test_returns_first_k_not_rejected_with_its_only_fit(
        self, n_rejected: int, expected_k: int, expected_fits: list[int]
    ) -> None:
        outcomes = {k: [BELOW] * N_BOOTSTRAP if k <= n_rejected else [ABOVE] for k in (1, 2, 3)}
        script = Script({1: T, 2: T, 3: T}, outcomes)

        result = script.select()

        assert type(result) is ComponentCountResult
        assert result.k == expected_k
        assert _fitted_sizes(script) == expected_fits
        assert result.mixture is script.sample_fits[expected_k - 1]

    def test_starts_from_min_components(self) -> None:
        script = Script({2: T}, {2: [ABOVE]})

        result = script.select(min_components=2)

        assert result.k == 2  # noqa: PLR2004
        assert _fitted_sizes(script) == [2, 3]

    def test_equal_bounds_need_one_fit_and_no_bootstrap(self) -> None:
        script = Script({})

        result = script.select(min_components=2, max_components=2)

        assert result.k == 2  # noqa: PLR2004
        assert _fitted_sizes(script) == [2]
        assert result.mixture is script.sample_fits[0]
        assert script.bootstrap_samples == []


class TestBootstrap:
    def test_generates_samples_of_the_same_size_from_the_tested_mixture(self) -> None:
        script = Script({1: T, 2: T}, {1: [BELOW] * N_BOOTSTRAP, 2: [BELOW] * N_BOOTSTRAP})

        script.select()

        sources = [record.source for record in script.bootstrap_samples]
        expected = [script.sample_fits[0]] * N_BOOTSTRAP + [script.sample_fits[1]] * N_BOOTSTRAP
        assert all(source is mixture for source, mixture in zip(sources, expected, strict=True))
        assert {record.values.shape for record in script.bootstrap_samples} == {SAMPLE.shape}

    def test_fits_both_mixtures_of_the_test_to_every_sample(self) -> None:
        script = Script({2: T}, {2: [BELOW] * N_BOOTSTRAP})

        script.select(min_components=2)

        assert [sorted(record.fitted_sizes) for record in script.bootstrap_samples] == [[2, 3]] * N_BOOTSTRAP

    def test_every_fit_uses_the_given_family(self) -> None:
        script = Script({1: T}, {1: [BELOW] * N_BOOTSTRAP})

        script.select()

        assert all(item is NORMAL for _, families, _ in script.initializer.calls for item in families)


class TestFailures:
    @pytest.mark.parametrize("n_components", [pytest.param(1, id="smaller"), pytest.param(2, id="larger")])
    def test_replaces_sample_whose_fit_fails(self, n_components: int) -> None:
        # The last successful sample decides: the test keeps k only if it draws a sample in place of the failed one.
        script = Script({1: T}, {1: [Failure(n_components)] + [BELOW] * 18 + [ABOVE]})

        result = script.select()

        assert result.k == 1
        assert len(script.bootstrap_samples) == N_BOOTSTRAP + 1

    def test_tolerates_n_bootstrap_failures_in_every_test(self) -> None:
        outcomes = [Failure(2)] * N_BOOTSTRAP + [BELOW] * N_BOOTSTRAP
        script = Script({1: T, 2: T}, {1: outcomes, 2: outcomes})

        result = script.select()

        assert result.k == 3  # noqa: PLR2004
        assert len(script.bootstrap_samples) == 4 * N_BOOTSTRAP

    @pytest.mark.parametrize(
        "n_before_success",
        [pytest.param(0, id="one-sample"), pytest.param(10, id="several-samples")],
    )
    def test_rejects_more_than_n_bootstrap_failures_in_one_test(self, n_before_success: int) -> None:
        last = Failure(2, InitializationError("last failure"))
        n_after_success = N_BOOTSTRAP - n_before_success
        script = Script(
            {1: T}, {1: [Failure(2)] * n_before_success + [BELOW] + [Failure(2)] * n_after_success + [last]}
        )

        with pytest.raises(
            StructureSelectionError, match="More than 19 fits to the bootstrap samples failed in the test of 1"
        ) as info:
            script.select()

        assert info.value.__cause__ is last.error

    @pytest.mark.parametrize("n_components", [pytest.param(1, id="first"), pytest.param(2, id="next")])
    def test_reports_mixture_that_cannot_be_fitted_to_the_sample(self, n_components: int) -> None:
        error = InitializationError("fit failed")
        script = Script({1: T}, sample_errors={n_components: error})

        with pytest.raises(
            StructureSelectionError, match=f"mixture of {n_components} components could not be fitted to the sample"
        ) as info:
            script.select()

        assert info.value.__cause__ is error

    @pytest.mark.parametrize(
        "where", [pytest.param("sample", id="sample"), pytest.param("bootstrap", id="bootstrap-sample")]
    )
    @pytest.mark.parametrize("n_components", [pytest.param(1, id="smaller"), pytest.param(2, id="larger")])
    def test_other_errors_pass_through_unchanged(self, where: str, n_components: int) -> None:
        error = RuntimeError("initializer failure")

        if where == "sample":
            script = Script({1: T}, sample_errors={n_components: error})
        else:
            script = Script({1: T}, {1: [Failure(n_components, error)]})

        with pytest.raises(RuntimeError) as info:
            script.select()

        assert info.value is error


class TestGenerators:
    def test_failures_on_one_sample_do_not_change_the_others(self) -> None:
        successes: list[float | Failure] = [BELOW] * N_BOOTSTRAP
        clean = Script({1: T, 2: T}, {1: successes, 2: successes})
        # The second sample of the first test fails twice, once at each of the two fits.
        with_failures = [BELOW, Failure(1), Failure(2), *successes[1:]]
        failing = Script({1: T, 2: T}, {1: with_failures, 2: successes})

        clean.select(random_state=7)
        failing.select(random_state=7)

        clean_values = _randomness_of_successes(clean)
        failing_values = _randomness_of_successes(failing)
        assert failing_values.pop(1) != clean_values.pop(1)
        assert failing_values == clean_values

    def test_integer_seed_reproduces_samples_and_fits(self) -> None:
        def randomness(seed: int) -> list[tuple[list[float], list[float]]]:
            script = Script({1: T}, {1: [BELOW] * N_BOOTSTRAP})
            script.select(random_state=seed)

            return _randomness_of_successes(script)

        assert randomness(7) == randomness(7)
        assert randomness(7) != randomness(8)

    def test_integer_seed_reproduces_fits_to_the_sample(self) -> None:
        def draws(seed: int) -> list[float]:
            script = Script({1: T}, {1: [ABOVE]})
            script.select(random_state=seed)

            return script.sample_draws

        assert len(draws(7)) == 2  # noqa: PLR2004
        assert draws(7) == draws(7)


def _randomness_of_successes(script: Script) -> list[tuple[list[float], list[float]]]:
    """Values of every sample without a failure and the random numbers that its fits drew."""

    return [
        (record.values.tolist(), record.draws)
        for record in script.bootstrap_samples
        if not isinstance(record.outcome, Failure)
    ]
