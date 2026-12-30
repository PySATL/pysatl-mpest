"""Base class of the rules that choose the bandwidth of a Gaussian kernel density estimate with the template method."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod
from typing import final

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike

from .._validation import check_finite_1d


class BandwidthSelector(ABC):
    """Rule that chooses the bandwidth of a Gaussian kernel density estimate by a univariate sample.

    Subclasses implement ``_select``. The template method :meth:`select` is final: it checks the sample and the
    bandwidth. The rules are deterministic.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        select
    """

    @final
    def select(self, X: ArrayLike) -> float:
        """Return the bandwidth chosen by the rule for the sample.

        Parameters
        ----------
        X : ArrayLike
            One-dimensional sample; the caller's array is not modified.

        Returns
        -------
        float
            Positive finite bandwidth.

        Raises
        ------
        ValueError
            If ``X`` is not one-dimensional, has fewer than two values or contains values that are not finite, or if
            the rule returns a bandwidth that is not a positive finite number. Errors of the rule itself pass through
            unchanged.
        """

        sample = check_finite_1d(X, "X")
        if len(sample) < 2:  # noqa: PLR2004
            raise ValueError(f"X must contain at least two values, got {len(sample)}.")
        value = float(self._select(sample))
        if not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"{type(self).__name__} returned the bandwidth {value}, which is not a positive finite number."
            )
        return value

    @abstractmethod
    def _select(self, X: npt.NDArray[np.float64]) -> float:
        """Return the bandwidth for the checked sample.

        The sample is a read-only one-dimensional ``float64`` array of at least two finite values. The value is
        checked by :meth:`select`.
        """
