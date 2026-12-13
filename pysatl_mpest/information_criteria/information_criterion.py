"""Base class of information criteria with the template method ``score``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from typing import final

import numpy as np
from numpy.typing import ArrayLike

from ..core import MixtureModel
from ..core._validation import sample_coverage
from ..typings import UnivariateFloatArray, UnivariateIntArray
from .exceptions import InformationCriterionError


class InformationCriterion(ABC):
    """Scores a fitted :class:`~pysatl_mpest.core.MixtureModel` on a sample; a lower value is better.

    Subclasses implement ``_score``. The template method :meth:`score` is final: it checks the input and the value.
    Values are comparable only between mixtures scored on the same sample.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        score
    """

    @final
    def score(self, X: ArrayLike, mixture: MixtureModel) -> float:
        """Return the value of the criterion of the mixture on the sample.

        Parameters
        ----------
        X : ArrayLike
            One-dimensional sample; the caller's array is not modified.
        mixture : MixtureModel
            The mixture to score.

        Returns
        -------
        float
            The value of the criterion.

        Raises
        ------
        ValueError
            If ``X`` is not one-dimensional, is empty or contains values that are not finite.
        TypeError
            If ``mixture`` is not a :class:`~pysatl_mpest.core.MixtureModel`.
        InformationCriterionError
            If the value of the criterion is not finite. The message is ``"The value of the criterion on the sample
            is {value}."``, followed by ``" {m} of {n} sample points are not covered by any component, for example
            {examples}."`` if some points have the log-density ``-inf``, and by ``" The density of the mixture is
            undefined at {m} of {n} sample points, for example {examples}."`` if some points have the log-density
            ``NaN`` or ``+inf``. ``examples`` are the values of at most the first three such points. Exceptions raised
            by ``_score`` pass through unchanged.
        """

        sample = _check_input(X, mixture)
        with np.errstate(all="ignore"):
            value = float(self._score(sample, mixture))
            if np.isfinite(value):
                return value
            raise _non_finite_error(value, sample, mixture)

    @abstractmethod
    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        """Return the value of the criterion on the checked sample.

        The sample is a read-only non-empty one-dimensional ``float64`` array of finite values. The value may be
        non-finite: :meth:`score` reports it.
        """


def _check_input(X: ArrayLike, mixture: object) -> UnivariateFloatArray:
    """Check the sample and the mixture, returning a read-only one-dimensional ``float64`` copy of the sample."""

    sample = np.array(X, dtype=np.float64)
    sample.flags.writeable = False
    if sample.ndim != 1:
        raise ValueError(f"X must be one-dimensional, got an array of shape {sample.shape}.")
    if len(sample) == 0:
        raise ValueError("X must not be empty.")
    if not np.isfinite(sample).all():
        raise ValueError("X must contain only finite values.")
    if not isinstance(mixture, MixtureModel):
        raise TypeError(f"mixture must be a MixtureModel, got {type(mixture).__name__}.")
    return sample


def _non_finite_error(value: float, X: UnivariateFloatArray, mixture: MixtureModel) -> InformationCriterionError:
    """Build the error that reports a non-finite value and the sample points that cause it."""

    coverage = sample_coverage(mixture, X)
    message = f"The value of the criterion on the sample is {value}."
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
    return InformationCriterionError(message)


def _point_examples(X: UnivariateFloatArray, indices: UnivariateIntArray) -> str:
    """Values of the sample in the first three points with the given indices."""

    return ", ".join(str(float(X[index])) for index in indices[:3])
