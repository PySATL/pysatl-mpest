"""Bayesian information criterion of a mixture on a sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np

from ..core import MixtureModel
from ..typings import UnivariateFloatArray
from .information_criterion import InformationCriterion


class BIC(InformationCriterion):
    r"""Bayesian information criterion of a mixture on a sample.

    Notes
    -----
    .. math::

        \mathrm{BIC} = -2\ell + p \ln n,

    where :math:`\ell` is :meth:`~pysatl_mpest.core.MixtureModel.loglikelihood` of the sample, :math:`p` is
    :attr:`~pysatl_mpest.core.MixtureModel.n_free_parameters` and :math:`n` is the size of the sample.

    See :ref:`the derivation and the properties of the criterion <math-ic-bic>`.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        score
    """

    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        """Return the BIC of the mixture on the checked sample."""

        return _bic(X, mixture)


def _bic(X: UnivariateFloatArray, mixture: MixtureModel) -> float:
    """Return ``-2 * mixture.loglikelihood(X) + mixture.n_free_parameters * log(len(X))``."""

    return float(-2.0 * mixture.loglikelihood(X) + mixture.n_free_parameters * np.log(len(X)))
