"""Integrated completed likelihood of a mixture on a sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
from scipy.special import log_softmax, xlogy

from ..core import MixtureModel
from ..typings import UnivariateFloatArray
from .bic import _bic
from .information_criterion import InformationCriterion


class ICL(InformationCriterion):
    r"""Integrated completed likelihood of a mixture on a sample: BIC with a penalty for overlapping components.

    Parameters
    ----------
    is_soft : bool, optional
        If ``False`` (default), the penalty uses the partition of the sample into the most probable components; if
        ``True``, the entropy of the posterior probabilities.

    Attributes
    ----------
    is_soft : bool
        The variant passed to the constructor.

    Notes
    -----
    .. math::

        \mathrm{ICL}_{\mathrm{hard}} = \mathrm{BIC} - 2 \sum_{i=1}^{n} \sum_{j=1}^{k} \hat z_{ij} \ln \tau_{ij},
        \qquad
        \mathrm{ICL}_{\mathrm{soft}} = \mathrm{BIC} - 2 \sum_{i=1}^{n} \sum_{j=1}^{k} \tau_{ij} \ln \tau_{ij},

    where :math:`\tau_{ij}` is the posterior probability of component :math:`j` at the point :math:`x_i`, the softmax
    of the row of :meth:`~pysatl_mpest.core.MixtureModel.component_lpdf_matrix` plus
    :attr:`~pysatl_mpest.core.MixtureModel.log_weights`, :math:`\hat z_{ij} = 1` for the component with the largest
    :math:`\tau_{ij}` (the smallest index among equal ones) and :math:`0` otherwise, :math:`0 \ln 0 = 0`, and
    :math:`\mathrm{BIC}` is the value of :class:`BIC`.

    See :ref:`the derivation and the properties of the criterion <math-ic-icl>`.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        score
    """

    def __init__(self, is_soft: bool = False) -> None:
        self.is_soft = is_soft

    def _score(self, X: UnivariateFloatArray, mixture: MixtureModel) -> float:
        """Return the ICL of the mixture on the checked sample."""

        return _bic(X, mixture) + _partition_term(X, mixture, self.is_soft)


def _partition_term(X: UnivariateFloatArray, mixture: MixtureModel, is_soft: bool) -> float:
    """Return the penalty ``-2 * sum(z * ln(tau))`` of the partition, hard or soft, on the checked sample."""

    log_tau = log_softmax(mixture.component_lpdf_matrix(X) + mixture.log_weights, axis=1)
    if is_soft:
        tau = np.exp(log_tau)
        return float(-2.0 * np.sum(xlogy(tau, tau)))
    # On equal posterior probabilities the choice of the component does not change the largest one, so the
    # tie-break of ``argmax`` is irrelevant for the value.
    return float(-2.0 * np.sum(np.max(log_tau, axis=1)))
