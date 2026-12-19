"""Akaike information criterion of a mixture on a sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from ..core import MixtureModel
from ..typings import UnivariateFloatArray
from .information_criterion import InformationCriterion


class AIC(InformationCriterion):
    r"""Akaike information criterion of a mixture on a sample.

    Notes
    -----
    .. math::

        \mathrm{AIC} = -2\ell + 2p,

    where :math:`\ell` is :meth:`~pysatl_mpest.core.MixtureModel.loglikelihood` of the sample and :math:`p` is
    :attr:`~pysatl_mpest.core.MixtureModel.n_free_parameters`.

    See :ref:`the derivation and the properties of the criterion <math-ic-aic>`.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        score
    """

    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        """Return ``-2 * mixture.loglikelihood(X) + 2 * mixture.n_free_parameters``."""

        return -2.0 * mixture.loglikelihood(X) + 2.0 * mixture.n_free_parameters
