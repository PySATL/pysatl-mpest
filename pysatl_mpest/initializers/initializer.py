"""Base class of initializers with the template method ``initialize``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import final

import numpy as np
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamily

from ..core import MixtureModel, _components
from ..core._validation import sample_coverage
from ..typings import UnivariateFloatArray, UnivariateIntArray
from .exceptions import InitializationError


class Initializer(ABC):
    """Builds a starting :class:`~pysatl_mpest.core.MixtureModel` from a sample and component families.

    Subclasses implement ``_initialize``. The template method :meth:`initialize` is final: it checks the input and the
    result, so every initializer, including a user-provided one, gives the same guarantees.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        initialize
    """

    @final
    def initialize(
        self,
        X: ArrayLike,
        families: Sequence[ParametricFamily],
        random_state: int | np.random.Generator | None = None,
    ) -> MixtureModel:
        """Build a starting mixture from the sample.

        Parameters
        ----------
        X : ArrayLike
            The sample. The caller's array is not modified: the initializer step gets a read-only one-dimensional
            ``float64`` copy.
        families : Sequence[ParametricFamily]
            One family per component of the mixture. The parametrization and the fixed parameters are chosen with
            ``family.view(...)``.
        random_state : int | numpy.random.Generator | None, optional
            Source of randomness. An integer seed gives the same mixture for the same arguments, independently of
            previous calls. A generator is used in place and advances, so two calls with it give different mixtures.
            ``None`` uses fresh entropy.

        Returns
        -------
        MixtureModel
            The starting mixture; component ``j`` belongs to ``families[j]``.

        Raises
        ------
        ValueError
            If the input is invalid, or if the initializer step returns a mixture whose components do not match
            ``families`` one to one in order. The latter is an error of the initializer implementation.
        TypeError
            If an element of ``families`` is not a ``ParametricFamily``.
        InitializationError
            If the log-likelihood of the starting mixture on the sample is not finite. The message is ``"The
            log-likelihood of the starting mixture on the sample is {value}."``, followed by ``" {m} of {n} sample
            points are not covered by any component, for example {examples}."`` if some points have the log-density
            ``-inf``, and by ``" The density of the mixture is undefined at {m} of {n} sample points, for example
            {examples}."`` if some points have the log-density ``NaN`` or ``+inf``. ``examples`` are the values of at
            most the first three such points. Exceptions raised by the initializer step pass through unchanged.
        """

        sample = _validate_input(X, families)
        rng = np.random.default_rng(random_state)
        mixture = self._initialize(sample, families, rng)
        _validate_result(mixture, sample, families)
        return mixture

    @abstractmethod
    def _initialize(
        self, X: UnivariateFloatArray, families: Sequence[ParametricFamily], rng: np.random.Generator
    ) -> MixtureModel:
        """Build the starting mixture from the checked input.

        The sample is a read-only one-dimensional ``float64`` array of finite values, with at least ``len(families)``
        points. The result is checked on the same array, so copy the sample before changing it. All randomness must come
        from ``rng``. Raise :class:`~.InitializationError` if this run fails and another run may succeed.
        """


def _validate_input(X: ArrayLike, families: Sequence[ParametricFamily]) -> UnivariateFloatArray:
    """Check the sample and families, returning a read-only one-dimensional ``float64`` copy of the sample."""

    if len(families) == 0:
        raise ValueError("families must not be empty.")

    for j, family in enumerate(families):
        if not isinstance(family, ParametricFamily):
            raise TypeError(f"families[{j}] must be a ParametricFamily, got {type(family).__name__}.")

    sample = np.array(X, dtype=np.float64)
    sample.flags.writeable = False
    if sample.ndim != 1:
        raise ValueError(f"X must be one-dimensional, got an array of shape {sample.shape}.")
    if not np.isfinite(sample).all():
        raise ValueError("X must contain only finite values.")

    n = len(sample)
    k = len(families)
    if n < k:
        raise ValueError(f"X has {n} points, fewer than the {k} families.")

    return sample


def _validate_result(mixture: MixtureModel, X: UnivariateFloatArray, families: Sequence[ParametricFamily]) -> None:
    """Check the number and the families of the components and the finiteness of the log-likelihood."""

    k = len(families)
    m = mixture.n_components
    if m != k:
        raise ValueError(f"The initializer returned {m} components for {k} families.")

    for j in range(k):
        expected = _components.family_key(families[j])
        received = _components.component_family_key(mixture[j])
        if received != expected:
            raise ValueError(
                f"Component {j} of the result is not from families[{j}]: "
                f"expected {_format_family_key(expected)}, got {_format_family_key(received)}."
            )

    # Warnings of both computations are suppressed: the InitializationError below reports the failure.
    with np.errstate(all="ignore"):
        loglikelihood = mixture.loglikelihood(X)
        if np.isfinite(loglikelihood):
            return
        coverage = sample_coverage(mixture, X)

    message = f"The log-likelihood of the starting mixture on the sample is {loglikelihood}."
    if len(coverage.uncovered) != 0:
        message += (
            f" {len(coverage.uncovered)} of {len(X)} sample points are not covered by any component, "
            f"for example {_point_examples(X, coverage.uncovered)}."
        )
    if len(coverage.undefined) != 0:
        message += (
            f" The density of the mixture is undefined at {len(coverage.undefined)} of {len(X)} sample points, "
            f"for example {_point_examples(X, coverage.undefined)}."
        )
    raise InitializationError(message)


def _format_family_key(key: _components.FamilyKey) -> str:
    """Human-readable form of a key produced by ``family_key`` and ``component_family_key``."""

    name, parametrization, fixed = key
    return f"family {name} in parametrization {parametrization} with fixed parameters {dict(fixed)}"


def _point_examples(X: UnivariateFloatArray, indices: UnivariateIntArray) -> str:
    """Values of the sample in the first three points with the given indices."""

    return ", ".join(str(float(X[index])) for index in indices[:3])
