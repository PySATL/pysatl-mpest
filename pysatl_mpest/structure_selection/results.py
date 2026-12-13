"""Results of the selectors of the structure of a mixture: the number of components and their families."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass, field

from pysatl_core.families import ParametricFamily

from ..core import MixtureModel


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentCountResult:
    """Number of components chosen by a :class:`ComponentCountSelector`.

    Parameters
    ----------
    k : int
        The number of components.
    mixture : MixtureModel | None
        The mixture fitted with ``k`` components, or None if the selector fits no mixture.

    Attributes
    ----------
    k : int
        The number of components.
    mixture : MixtureModel | None
        The mixture fitted with ``k`` components, or None if the selector fits no mixture.
    """

    k: int
    mixture: MixtureModel | None


@dataclass(frozen=True, slots=True, kw_only=True)
class StructureCandidate(ComponentCountResult):
    """Families of the components of a mixture: a candidate of a :class:`StructureSelector`.

    The number of components ``k`` is ``len(families)`` and is not passed.

    Parameters
    ----------
    families : tuple[ParametricFamily, ...]
        The family of every component, ``families[j]`` for component ``j``; families may repeat.
    mixture : MixtureModel | None
        The mixture fitted with these families, or None if the selector fits no mixture.
    score : float | None
        The value by which the selector ranked the candidate; comparable only within one ranking. None if the selector
        does not score.

    Attributes
    ----------
    families : tuple[ParametricFamily, ...]
        The family of every component, ``families[j]`` for component ``j``; families may repeat.
    k : int
        The number of components, ``len(families)``.
    mixture : MixtureModel | None
        The mixture fitted with these families, or None if the selector fits no mixture.
    score : float | None
        The value by which the selector ranked the candidate; comparable only within one ranking. None if the selector
        does not score.
    """

    k: int = field(init=False)
    families: tuple[ParametricFamily, ...]
    score: float | None

    def __post_init__(self) -> None:
        """Derive ``k`` from the families."""

        object.__setattr__(self, "k", len(self.families))


# Narrowing mixture and score is the point of the class; mypy checks it against the __replace__ that it synthesizes for
# Python 3.13.
@dataclass(frozen=True, slots=True, kw_only=True)
class FittedStructureCandidate(StructureCandidate):  # type: ignore[override]
    """Candidate with a fitted mixture and its value of the criterion.

    Parameters
    ----------
    families : tuple[ParametricFamily, ...]
        The family of every component, ``families[j]`` for component ``j``; families may repeat.
    mixture : MixtureModel
        The mixture fitted with these families.
    score : float
        The value by which the selector ranked the candidate; comparable only within one ranking.

    Attributes
    ----------
    families : tuple[ParametricFamily, ...]
        The family of every component, ``families[j]`` for component ``j``; families may repeat.
    k : int
        The number of components, ``len(families)``.
    mixture : MixtureModel
        The mixture fitted with these families.
    score : float
        The value by which the selector ranked the candidate; comparable only within one ranking.
    """

    mixture: MixtureModel
    score: float


@dataclass(frozen=True, slots=True, kw_only=True)
class StructureRanking[CandidateT: StructureCandidate]:
    """Candidates of a :class:`StructureSelector` from the best to the worst.

    Parameters
    ----------
    candidates : tuple[CandidateT, ...]
        The candidates, non-empty, the best first.

    Attributes
    ----------
    candidates : tuple[CandidateT, ...]
        The candidates, non-empty, the best first.
    best : CandidateT
        The best candidate, the first one.

    Raises
    ------
    ValueError
        If ``candidates`` is empty.
    """

    candidates: tuple[CandidateT, ...]

    def __post_init__(self) -> None:
        """Reject an empty ranking."""

        if not self.candidates:
            raise ValueError("candidates must not be empty.")

    @property
    def best(self) -> CandidateT:
        """CandidateT: The best candidate, the first one."""

        return self.candidates[0]
