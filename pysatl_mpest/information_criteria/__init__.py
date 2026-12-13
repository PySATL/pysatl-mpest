"""Information criteria that score a fitted :class:`~pysatl_mpest.core.MixtureModel` on a sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .aic import AIC
from .bic import BIC
from .caic import CAIC
from .exceptions import InformationCriterionError
from .icl import ICL
from .information_criterion import InformationCriterion

__all__ = ["AIC", "BIC", "CAIC", "ICL", "InformationCriterion", "InformationCriterionError"]
