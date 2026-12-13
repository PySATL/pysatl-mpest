"""Selector of the structure of a mixture by an information criterion over the multisets of families of a pool."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import itertools
import warnings
from collections.abc import Callable, Mapping, Sequence, Set
from pathlib import Path
from typing import Any

import numpy as np
from pysatl_core.families import ParametricFamily, ParametricFamilyRegister

from ...estimators import BaseEstimator
from ...information_criteria import InformationCriterion, InformationCriterionError
from ...initializers import InitializationError, Initializer, RefiningInitializer
from ...typings import UnivariateFloatArray
from ..component_count_selector import ComponentCountSelector
from ..exceptions import StructureSelectionError
from ..results import ComponentCountResult, FittedStructureCandidate, StructureRanking
from ..structure_selector import StructureSelector

_WARN_CANDIDATES = 100  # the number of candidates after which ``rank`` warns
_PACKAGE_DIR = str(Path(__file__).parents[1])  # the directory of the package, skipped by the warning's location


class CriterionStructureSelector(StructureSelector[FittedStructureCandidate]):
    """Selector of the structure of a mixture by an information criterion over the multisets of families of a pool.

    Every multiset of families of ``pool`` of every size from ``min_components`` to ``max_components``, or of the size
    chosen by ``count_selector``, is fitted and scored by ``criterion``; a lower value is better. The rules of
    :meth:`rank` and :meth:`select` are listed in the notes.

    Parameters
    ----------
    criterion : InformationCriterion
        The criterion of the candidates.
    pool : Set[ParametricFamily]
        Registered families of the components; views of families are rejected.
    max_components : int | numpy.integer
        The positive upper bound of the number of components.
    initializer : Initializer
        The initializer that fits every candidate.
    min_components : int | numpy.integer, optional
        The lower bound of the number of components, 1 by default.
    count_selector : ComponentCountSelector[ComponentCountResult] | None, optional
        The first stage: if set, only the candidates of the number of components it selects are fitted.
    estimator : BaseEstimator | None, optional
        If set, the start of ``initializer`` is refined by it as in
        :class:`~pysatl_mpest.initializers.RefiningInitializer`.
    fit_kwargs : Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None, optional
        Keyword arguments of ``fit`` of ``estimator``, as in :class:`~pysatl_mpest.initializers.RefiningInitializer`.

    Attributes
    ----------
    criterion : InformationCriterion
        The criterion of the candidates, the same object that was passed to the constructor.
    pool : frozenset[ParametricFamily]
        A frozen copy of ``pool``.
    max_components : int
        The positive upper bound of the number of components.
    min_components : int
        The lower bound of the number of components.
    count_selector : ComponentCountSelector[ComponentCountResult] | None
        The first stage, the same object that was passed to the constructor.
    initializer : Initializer
        The initializer that fits every candidate, the same object that was passed to the constructor.
    estimator : BaseEstimator | None
        The estimator that refines the start, the same object that was passed to the constructor.
    fit_kwargs : Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None
        The keyword arguments of ``fit``, the same object that was passed to the constructor.

    Raises
    ------
    TypeError
        If an argument has the wrong type, or ``fit_kwargs`` do not fit the signature of ``fit`` of ``estimator``.
    ValueError
        If ``pool`` is empty or contains a view or an unregistered family, ``min_components`` or ``max_components`` is
        not a positive integer, ``min_components`` is greater than ``max_components``, or ``fit_kwargs`` are passed
        without ``estimator``.

    Notes
    -----
    - Ties go to fewer components, then fewer free parameters, then the order of the family names.
    - :meth:`rank` and :meth:`select` warn with ``UserWarning`` before fitting more than 100 candidates.
    - A candidate whose fit raises :class:`~pysatl_mpest.initializers.InitializationError` or whose score raises
      :class:`~pysatl_mpest.information_criteria.InformationCriterionError` is left out of the ranking; other errors
      propagate.
    - :class:`~.StructureSelectionError` is raised if no candidate is fitted or the size chosen by ``count_selector``
      is outside ``[min_components, max_components]``.
    - Candidate ``i`` in the order of the enumeration is fitted with child ``i`` of the generator; with
      ``count_selector`` it gets the first child, and the candidates the following ones.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        rank
        select
    """

    criterion: InformationCriterion
    pool: frozenset[ParametricFamily]
    min_components: int
    count_selector: ComponentCountSelector[ComponentCountResult] | None
    initializer: Initializer
    estimator: BaseEstimator | None
    fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None

    def __init__(
        self,
        criterion: InformationCriterion,
        pool: Set[ParametricFamily],
        max_components: int | np.integer,
        initializer: Initializer,
        *,
        min_components: int | np.integer = 1,
        count_selector: ComponentCountSelector[ComponentCountResult] | None = None,
        estimator: BaseEstimator | None = None,
        fit_kwargs: Mapping[str, Any] | Callable[[Sequence[ParametricFamily]], Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__(max_components)
        if not isinstance(criterion, InformationCriterion):
            raise TypeError(f"criterion must be an InformationCriterion, got {type(criterion).__name__}.")
        self.criterion = criterion
        self.pool = _check_pool(pool)
        self.min_components = _check_min_components(min_components, self.max_components)
        if count_selector is not None and not isinstance(count_selector, ComponentCountSelector):
            raise TypeError(
                f"count_selector must be a ComponentCountSelector or None, got {type(count_selector).__name__}."
            )
        self.count_selector = count_selector
        if not isinstance(initializer, Initializer):
            raise TypeError(f"initializer must be an Initializer, got {type(initializer).__name__}.")
        self.initializer = initializer
        if estimator is None and fit_kwargs is not None:
            raise ValueError("fit_kwargs require an estimator.")
        if estimator is not None:
            # The construction checks the estimator and fit_kwargs against the role of refining the start.
            RefiningInitializer(initializer, estimator, fit_kwargs=fit_kwargs)
        self.estimator = estimator
        self.fit_kwargs = fit_kwargs

    def _rank(self, X: UnivariateFloatArray, rng: np.random.Generator) -> StructureRanking[FittedStructureCandidate]:
        """Fit the candidates of the chosen sizes and rank them by the criterion."""

        if self.count_selector is None:
            sizes: Sequence[int] = range(self.min_components, self.max_components + 1)
        else:
            count_rng = rng.spawn(1)[0]
            k_hat = self.count_selector.select(X, random_state=count_rng).k
            if not self.min_components <= k_hat <= self.max_components:
                raise StructureSelectionError(
                    f"The count selector chose {k_hat} components, "
                    f"outside [{self.min_components}, {self.max_components}]."
                )
            sizes = [k_hat]

        families = sorted(self.pool, key=lambda family: str(family.name))
        candidates = [multiset for k in sizes for multiset in itertools.combinations_with_replacement(families, k)]
        n = len(candidates)
        if n > _WARN_CANDIDATES:
            warnings.warn(
                f"CriterionStructureSelector will fit {n} candidates.",
                UserWarning,
                skip_file_prefixes=(_PACKAGE_DIR,),
            )

        fitter: Initializer = self.initializer
        if self.estimator is not None:
            fitter = RefiningInitializer(self.initializer, self.estimator, fit_kwargs=self.fit_kwargs)

        children = rng.spawn(n)
        fitted: list[FittedStructureCandidate] = []
        last_error: Exception | None = None
        for candidate_families, child in zip(candidates, children):
            try:
                mixture = fitter.initialize(X, candidate_families, random_state=child)
                score = self.criterion.score(X, mixture)
            except (InitializationError, InformationCriterionError) as error:
                last_error = error
                continue
            fitted.append(FittedStructureCandidate(families=candidate_families, mixture=mixture, score=score))

        if not fitted:
            raise StructureSelectionError(
                f"None of the {n} candidates was fitted; the last reason: {last_error}"
            ) from last_error
        return StructureRanking(candidates=tuple(sorted(fitted, key=_ranking_key)))


def _check_pool(value: object) -> frozenset[ParametricFamily]:
    """Check that the pool is a non-empty set of registered families and return a frozen copy of it."""

    if not isinstance(value, Set):
        raise TypeError(f"pool must be a set of families, got {type(value).__name__}.")
    if len(value) == 0:
        raise ValueError("pool must not be empty.")
    for family in value:
        if not isinstance(family, ParametricFamily):
            raise TypeError(f"pool must contain only families, got {type(family).__name__}.")
        if (
            not ParametricFamilyRegister.contains(family.name)
            or ParametricFamilyRegister.get(family.name) is not family
        ):
            raise ValueError(
                f"pool must contain only registered families; {family.name} is a view or is not registered."
            )
    return frozenset(value)


def _check_min_components(value: object, max_components: int) -> int:
    """Check that the lower bound is a positive integer not above the upper bound and return it as ``int``."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"min_components must be a positive integer, got {value!r}.")
    if value > max_components:
        raise ValueError(f"min_components = {value} is greater than max_components = {max_components}.")
    return int(value)


def _ranking_key(candidate: FittedStructureCandidate) -> tuple[float, int, int, tuple[str, ...]]:
    """Order of the candidates: the value, then the number of components, the free parameters and the family names."""

    return (
        candidate.score,
        candidate.k,
        candidate.mixture.n_free_parameters,
        tuple(str(family.name) for family in candidate.families),
    )
