"""Selection of the structure of a mixture by a sample: the number of components, or them with their families."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .component_count_selector import ComponentCountSelector
from .count_selectors import KDEPeaksCountSelector
from .exceptions import StructureSelectionError
from .results import ComponentCountResult, FittedStructureCandidate, StructureCandidate, StructureRanking
from .structure_selector import StructureSelector

__all__ = [
    "ComponentCountResult",
    "ComponentCountSelector",
    "FittedStructureCandidate",
    "KDEPeaksCountSelector",
    "StructureCandidate",
    "StructureRanking",
    "StructureSelectionError",
    "StructureSelector",
]
