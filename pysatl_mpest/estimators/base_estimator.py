"""Abstract base class for mixture model parameter estimators."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod

from numpy.typing import ArrayLike

from ..core import MixtureModel


class BaseEstimator(ABC):
    """Abstract base class for mixture model parameter estimators.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        fit
    """

    @abstractmethod
    def fit(self, X: ArrayLike, mixture: MixtureModel) -> MixtureModel:
        """Fit mixture model parameters to input data.

        The estimator checks the starting mixture on the sample before fitting and raises
        ``ValueError`` if the start does not cover the sample, its density at a sample point is
        undefined, or a component has zero weight. Estimators built on
        :class:`~pysatl_mpest.estimators.iterative.Pipeline` get this check from ``Pipeline.fit``;
        other estimators call the common checks themselves.

        Parameters
        ----------
        X : ArrayLike
            Input data sample.
        mixture : MixtureModel
            Initial mixture model to fit; not modified in-place.

        Returns
        -------
        MixtureModel
            Fitted mixture model with estimated parameters.

        Raises
        ------
        ValueError
            If the starting mixture does not cover a sample point, its log-density at a sample
            point is undefined, or a component has zero weight.
        """
