from typing import Any, Callable, Mapping, Sequence
from numpy.typing import ArrayLike
import numpy as np
from pysatl_core.families import ParametricFamily, ParametricFamilyRegister
from pysatl_mpest.core.mixture import MixtureModel
from pysatl_mpest.estimators.base_estimator import BaseEstimator
from pysatl_mpest.initializers.initializer import Initializer
from pysatl_mpest.initializers.refining import RefiningInitializer
from pysatl_mpest.structure_selection.component_count_selector import ComponentCountSelector
from pysatl_mpest.structure_selection.results import ComponentCountResult
from pysatl_mpest.structure_selection.structure_selectors.criterion import _check_min_components
from pysatl_mpest.typings import IntScalar, Scalar, UnivariateFloatArray


class BootstrapLRTCountSelector(ComponentCountSelector[ComponentCountResult]):
    family: ParametricFamily
    min_components: int
    n_bootstrap: int
    alpha: float
    initializer: Initializer
    estimator: BaseEstimator | None
    fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None

    def __init__(self, 
                 family: ParametricFamily,
                 max_components: IntScalar, 
                 initializer: Initializer,
                 *,
                 n_bootstrap: IntScalar = 199,
                 alpha: Scalar = 0.1,
                 estimator: BaseEstimator | None = None,
                 fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None = None,
                 min_components: IntScalar = 1
                  ) -> None:

        super().__init__(max_components)
        self.family = _check_family(family)
        self.min_components = _check_min_components(min_components, self.max_components)
        self.n_bootstrap = _check_n_bootstrap(n_bootstrap)
        self.alpha = _check_alpha(alpha)

        if 1 / (self.n_bootstrap + 1) > self.alpha:
            raise ValueError(
                f"The test never rejects with n_bootstrap = {self.n_bootstrap} and alpha = {self.alpha}: "
                f"the smallest p-value is 1 / (n_bootstrap + 1)."
            )

        if not isinstance(initializer, Initializer):
            raise TypeError(f"initializer must be an Initializer, got {type(initializer).__name__}.")
        self.initializer = initializer

        if estimator is None and fit_kwargs is not None:
            raise ValueError("fit_kwargs require an estimator.")
        if estimator is not None:
            # The construction checks the estimator and fit_kwargs against the role of refining the start.
            self._fitter = RefiningInitializer(initializer, estimator, fit_kwargs=fit_kwargs)

        self.estimator = estimator
        self.fit_kwargs = fit_kwargs

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
        if self.min_components == self.max_components:
            return ComponentCountResult(k=self.min_components, mixture=self._fit(X, self.min_components, rng))

        n_samples = len(X)

        for k0 in range(self.min_components, self.max_components):
            mixture0 = self._fit(X, k0, rng)
            mixture1 = self._fit(X, k0 + 1, rng)

            t = 2 * (mixture1.loglikelihood(X) - mixture0.loglikelihood(X))
            counter = 0
            for _ in range(self.n_bootstrap):
                bootstrap_X = mixture0.generate(n_samples, random_state=rng.spawn(1)[0])
                bootstrap_mixture0 = self._fit(bootstrap_X, k0, rng)
                bootstrap_mixture1 = self._fit(bootstrap_X, k0 + 1, rng)

                bootstrap_t = 2 * (bootstrap_mixture1.loglikelihood(bootstrap_X) - bootstrap_mixture0.loglikelihood(bootstrap_X))
                if bootstrap_t >= t:
                    counter += 1

            p_value = (1 + counter) / (self.n_bootstrap + 1)
            if p_value > self.alpha:
                return ComponentCountResult(k=k0, mixture=mixture0)

        return ComponentCountResult(k=self.max_components, mixture=self._fit(X, self.max_components, rng))

    def _fit(self, X: UnivariateFloatArray, n_components: int, rng: np.random.Generator) -> MixtureModel:
        return self._fitter.initialize(X, [self.family for _ in range(n_components)], rng.spawn(1)[0])


def _check_family(value: object) -> ParametricFamily:
    """Check that the family is registered and return it."""

    if not isinstance(value, ParametricFamily):
        raise TypeError(f"family must be a ParametricFamily, got {type(value).__name__}.")
    if not ParametricFamilyRegister.contains(value.name) or ParametricFamilyRegister.get(value.name) is not value:
        raise ValueError(f"family must be a registered family; {value.name} is a view or is not registered.")

    return value


def _check_n_bootstrap(value: object) -> int:
    """Check that the number of bootstrap samples is a positive integer and return it as ``int``."""

    if isinstance(value, bool) or not isinstance(value, IntScalar) or value < 1:
        raise ValueError(f"n_bootstrap must be a positive integer, got {value!r}.")

    return int(value)


def _check_alpha(value: object) -> float:
    """Check that the significance level is a number between 0 and 1 and return it as ``float``."""

    if isinstance(value, bool) or not isinstance(value, Scalar):
        raise TypeError(f"alpha must be a number, got {type(value).__name__}.")

    number = float(value)

    if not 0 < number < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {value}.")

    return number
