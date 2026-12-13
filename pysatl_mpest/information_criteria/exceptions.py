"""Errors of the information criteria."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


class InformationCriterionError(Exception):
    """A mixture has no finite value of the criterion on the sample.

    This class is not a :class:`ValueError`: errors of the input are.
    """
