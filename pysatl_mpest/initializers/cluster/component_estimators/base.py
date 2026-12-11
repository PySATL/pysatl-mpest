"""Contract of a component estimator: how the parameters of one component are estimated from a cluster."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from abc import ABC, abstractmethod

from pysatl_core.families import ParametricFamily

from ....typings import UnivariateFloatArray


class ComponentEstimator(ABC):
    """Estimate the free parameters of one component from the points of a cluster.

    The result is checked by :func:`~pysatl_mpest.initializers.cluster._table._pair.evaluate_pair` for every estimator,
    so an estimator does not repeat these checks.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        supports
        estimate
    """

    @abstractmethod
    def supports(self, family: ParametricFamily) -> bool:
        """Whether the estimator can estimate the family in its parametrization.

        Parameters fixed via ``family.view(...)`` do not affect the answer.

        Parameters
        ----------
        family : ParametricFamily

        Returns
        -------
        bool
            Whether :meth:`estimate` accepts the family.
        """

    @abstractmethod
    def estimate(self, X: UnivariateFloatArray, h: UnivariateFloatArray, family: ParametricFamily) -> dict[str, float]:
        """Estimate the free parameters of a component of the family from one cluster.

        Parameters
        ----------
        X : UnivariateFloatArray
            The whole sample.
        h : UnivariateFloatArray
            Column of the partition matrix as ``float64``: 1.0 for the points of the cluster and 0.0 for
            the others. Points of the cluster outside the support of a family whose support does not depend on
            its parameters have the value 0.0 as well, so the estimator does not see them.
        family : ParametricFamily

        Returns
        -------
        dict[str, float]
            Values of the free parameters of the family only. Parameters fixed via ``family.view(...)``
            are never returned.

        Raises
        ------
        NotImplementedError
            If the family is not supported.
        ComponentEstimationError
            If the cluster has too little data for the formulas of the estimator.
        """
