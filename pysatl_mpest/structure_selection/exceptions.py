"""Exception of the structure selection."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


class StructureSelectionError(Exception):
    """The selection of the structure failed on this sample.

    This class is not a :class:`ValueError`: errors of the input and of the configuration are.
    """
