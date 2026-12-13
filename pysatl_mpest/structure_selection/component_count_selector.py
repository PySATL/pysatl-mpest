"""Role of the selectors of the number of components of a mixture with the template method ``select``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from typing import final

import numpy as np
from numpy.typing import ArrayLike

from ..typings import UnivariateFloatArray
from .results import ComponentCountResult


class ComponentCountSelector[ResultT: ComponentCountResult](ABC):
    """Selector of the number of components of a mixture by a univariate sample.

    Subclasses implement ``_select``; the template method :meth:`select` is final: it checks the sample and creates the
    generator.

    Parameters
    ----------
    max_components : int | numpy.integer
        The positive upper bound of the number of components.

    Attributes
    ----------
    max_components : int
        The positive upper bound of the number of components.

    Raises
    ------
    ValueError
        If ``max_components`` is not a positive integer.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    max_components: int

    def __init__(self, max_components: int | np.integer) -> None:
        self.max_components = _check_max_components(max_components)

    @final
    def select(self, X: ArrayLike, random_state: int | np.random.Generator | None = None) -> ResultT:
        """Return the number of components chosen for the sample.

        Parameters
        ----------
        X : ArrayLike
            One-dimensional sample; the caller's array is not modified.
        random_state : int | numpy.random.Generator | None, optional
            Source of randomness of the selector: an integer seed reproduces the result, a generator is used in place
            and advances, ``None`` uses fresh entropy.

        Returns
        -------
        ResultT
            The result of the selector.

        Raises
        ------
        ValueError
            If ``X`` is not one-dimensional, is empty or contains values that are not finite. Errors of the selector
            pass through unchanged.
        """

        sample = _check_sample(X)
        rng = np.random.default_rng(random_state)
        return self._select(sample, rng)

    @abstractmethod
    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ResultT:
        """Return the result for the checked sample.

        The sample is a read-only non-empty one-dimensional ``float64`` array of finite values. All randomness must come
        from ``rng``; a nested selector gets a child generator of it.
        """


def _check_max_components(value: object) -> int:
    """Check that the upper bound is a positive integer and return it as ``int``."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"max_components must be a positive integer, got {value!r}.")
    return int(value)


def _check_sample(X: ArrayLike) -> UnivariateFloatArray:
    """Check the sample and return a read-only one-dimensional ``float64`` copy of it."""

    sample = np.array(X, dtype=np.float64)
    sample.flags.writeable = False
    if sample.ndim != 1:
        raise ValueError(f"X must be one-dimensional, got an array of shape {sample.shape}.")
    if len(sample) == 0:
        raise ValueError("X must not be empty.")
    if not np.isfinite(sample).all():
        raise ValueError("X must contain only finite values.")
    return sample
