"""Selection of the structure of a mixture by a sample: the number of components, or them with their families."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .component_count_selector import ComponentCountSelector
from .count_selectors import BootstrapLRTCountSelector, KDEPeaksCountSelector
from .exceptions import StructureSelectionError
from .results import ComponentCountResult, FittedStructureCandidate, StructureCandidate, StructureRanking
from .structure_selector import StructureSelector
from .structure_selectors import CriterionStructureSelector

__all__ = [
    "BootstrapLRTCountSelector",
    "ComponentCountResult",
    "ComponentCountSelector",
    "CriterionStructureSelector",
    "FittedStructureCandidate",
    "KDEPeaksCountSelector",
    "StructureCandidate",
    "StructureRanking",
    "StructureSelectionError",
    "StructureSelector",
]
