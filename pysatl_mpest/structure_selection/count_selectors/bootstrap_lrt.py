"""Selector of the number of components by the sequential bootstrap likelihood ratio test."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
from pysatl_core.families import ParametricFamily, ParametricFamilyRegister

from ...core import MixtureModel
from ...initializers import InitializationError, Initializer
from ...typings import IntScalar, Scalar, UnivariateFloatArray
from ..component_count_selector import ComponentCountSelector
from ..exceptions import StructureSelectionError
from ..results import ComponentCountResult
from ..structure_selectors.criterion import _check_min_components


class BootstrapLRTCountSelector(ComponentCountSelector[ComponentCountResult]):
    """Selector of the number of components by the sequential bootstrap likelihood ratio test.

    Starting from ``min_components``, a mixture of ``k`` components of one family is tested against a mixture of
    ``k + 1`` components. The first ``k`` that is not rejected is selected, or ``max_components`` if all are rejected.

    :meth:`select` raises :class:`~.StructureSelectionError` if a mixture cannot be fitted to the sample, or if more
    than ``n_bootstrap`` fits to the bootstrap samples of one test fail.

    Parameters
    ----------
    family : ParametricFamily
        The registered family of all components.
    max_components : int | numpy.integer
        The positive upper bound of the number of components.
    initializer : Initializer
        The initializer that fits the mixtures. The test needs maximum likelihood fits: refine the start by an estimator
        with :class:`~pysatl_mpest.initializers.RefiningInitializer`.
    n_bootstrap : int | numpy.integer, optional
        The number of bootstrap samples of one test.
    alpha : float, optional
        The significance level of one test, at least ``1 / (n_bootstrap + 1)`` and less than 1.
    min_components : int | numpy.integer, optional
        The number of components to start from, at most ``max_components``.

    Attributes
    ----------
    family, max_components, min_components, n_bootstrap, alpha, initializer
        The arguments of the constructor; the numbers are converted to ``int`` and ``float``.

    Raises
    ------
    TypeError
        If ``family``, ``initializer`` or ``alpha`` has a wrong type.
    ValueError
        If ``family`` is not registered, a bound or ``n_bootstrap`` is not a positive integer, or a number is outside
        its range.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    family: ParametricFamily
    min_components: int
    n_bootstrap: int
    alpha: float
    initializer: Initializer

    def __init__(
        self,
        family: ParametricFamily,
        max_components: IntScalar,
        initializer: Initializer,
        *,
        n_bootstrap: IntScalar = 199,
        alpha: Scalar = 0.05,
        min_components: IntScalar = 1,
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

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ComponentCountResult:
        """Test ``k`` against ``k + 1`` components in ascending order and select the first ``k`` not rejected."""

        n_samples = len(X)

        try:
            mixture0 = self._fit_mixture(X, self.min_components, rng)
        except InitializationError as error:
            raise StructureSelectionError(
                f"The mixture of {self.min_components} components could not be fitted to the sample."
            ) from error

        for k0 in range(self.min_components, self.max_components):
            try:
                mixture1 = self._fit_mixture(X, k0 + 1, rng)
            except InitializationError as error:
                raise StructureSelectionError(
                    f"The mixture of {k0 + 1} components could not be fitted to the sample."
                ) from error

            t = _statistic(X, next_mixture=mixture1, curr_mixture=mixture0)
            exceed_counter = 0
            error_counter = 0
            for _ in range(self.n_bootstrap):
                child = rng.spawn(1)[0]

                while True:
                    bootstrap_X = mixture0.generate(n_samples, random_state=child)

                    try:
                        bootstrap_mixture0 = self._fit_mixture(bootstrap_X, k0, child)
                        bootstrap_mixture1 = self._fit_mixture(bootstrap_X, k0 + 1, child)
                        break
                    except InitializationError as error:
                        error_counter += 1

                        if error_counter > self.n_bootstrap:
                            raise StructureSelectionError(
                                f"More than {self.n_bootstrap} fits to the bootstrap samples failed "
                                f"in the test of {k0} components."
                            ) from error

                bootstrap_t = _statistic(bootstrap_X, next_mixture=bootstrap_mixture1, curr_mixture=bootstrap_mixture0)
                if bootstrap_t >= t:
                    exceed_counter += 1

                p_value = (1 + exceed_counter) / (self.n_bootstrap + 1)
                if p_value > self.alpha:
                    return ComponentCountResult(k=k0, mixture=mixture0)

            mixture0 = mixture1

        return ComponentCountResult(k=self.max_components, mixture=mixture0)

    def _fit_mixture(self, X: UnivariateFloatArray, n_components: int, rng: np.random.Generator) -> MixtureModel:
        """Fit a mixture of ``n_components`` components of ``family`` to the sample."""

        return self.initializer.initialize(X, [self.family] * n_components, rng)


def _statistic(X: UnivariateFloatArray, *, next_mixture: MixtureModel, curr_mixture: MixtureModel) -> Scalar:
    """Return the likelihood ratio statistic of the sample: twice the gain in log-likelihood of ``next_mixture``."""

    return 2 * (next_mixture.loglikelihood(X) - curr_mixture.loglikelihood(X))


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
