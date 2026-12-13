"""Information criteria that score a fitted :class:`~pysatl_mpest.core.MixtureModel` on a sample."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .exceptions import InformationCriterionError
from .information_criterion import InformationCriterion

__all__ = ["InformationCriterion", "InformationCriterionError"]
