"""Role of the selectors of the number of components together with the families, with the method ``rank``."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import abstractmethod
from typing import final

import numpy as np
from numpy.typing import ArrayLike

from ..typings import UnivariateFloatArray
from .component_count_selector import ComponentCountSelector, _check_sample
from .results import StructureCandidate, StructureRanking


class StructureSelector[ResultT: StructureCandidate](ComponentCountSelector[ResultT]):
    """Selector of the number of components together with their families by a univariate sample.

    Subclasses implement ``_rank``; :meth:`select` returns the best candidate of :meth:`rank`. A structure selector is
    also a :class:`ComponentCountSelector`.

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

        rank
        select
    """

    @final
    def rank(self, X: ArrayLike, random_state: int | np.random.Generator | None = None) -> StructureRanking[ResultT]:
        """Return the candidates for the sample from the best to the worst.

        Parameters
        ----------
        X : ArrayLike
            One-dimensional sample; the caller's array is not modified.
        random_state : int | numpy.random.Generator | None, optional
            Source of randomness of the selector, as in :meth:`select`.

        Returns
        -------
        StructureRanking[ResultT]
            The candidates, the best first.

        Raises
        ------
        ValueError
            If ``X`` is not one-dimensional, is empty or contains values that are not finite. Errors of the selector
            pass through unchanged.
        """

        sample = _check_sample(X)
        rng = np.random.default_rng(random_state)
        return self._rank(sample, rng)

    def _select(self, X: UnivariateFloatArray, rng: np.random.Generator) -> ResultT:
        """Return the best candidate of :meth:`_rank`."""

        return self._rank(X, rng).best

    @abstractmethod
    def _rank(self, X: UnivariateFloatArray, rng: np.random.Generator) -> StructureRanking[ResultT]:
        """Return the ranking for the checked sample.

        The sample is a read-only non-empty one-dimensional ``float64`` array of finite values. All randomness must come
        from ``rng``; a nested selector gets a child generator of it.
        """
