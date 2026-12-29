"""Lazy component table with shared records of identical families and assembly of the starting mixture."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Sequence

import numpy as np
from pysatl_core.families import ParametricFamily, ParametricFamilyDistribution

from ....core import MixtureModel, _components
from ....typings import MultivariateFloatArray, UnivariateFloatArray, UnivariateIntArray
from ...exceptions import ComponentEstimationError
from ..component_estimators.base import ComponentEstimator
from ..table import ComponentTable
from ._pair import PairEvaluation, evaluate_pair


class LazyComponentTable(ComponentTable):
    """Component table that evaluates a pair when it is first requested and remembers the result.

    Identical families share records, so with ``d`` distinct families and ``k`` clusters there are at most
    ``d · k`` evaluations.

    Parameters
    ----------
    X : UnivariateFloatArray
        The whole sample. It is stored as the same object.
    H : MultivariateFloatArray
        Hard partition matrix of shape ``(n, k)`` without empty columns. It is stored as the same object.
    families : Sequence[ParametricFamily]
        The ``k`` families of the components.
    component_estimator : ComponentEstimator
    min_relative_width : float
        Coefficient ``c`` of the minimal relative width.
    relaxed : bool, optional
        If ``True``, pairs are evaluated in the soft mode of :func:`~._pair.evaluate_pair`, a heuristic fallback
        of :class:`~pysatl_mpest.initializers.ClusterInitializer`. Its records are not shared with a strict table.

    Attributes
    ----------
    X : UnivariateFloatArray
        The whole sample, the same object that was passed to the constructor.
    H : MultivariateFloatArray
        The partition matrix, the same object that was passed to the constructor.
    families : tuple[ParametricFamily, ...]
        The families of the components.
    k : int
        Number of families, equal to the number of clusters.

    Methods
    -------
    .. autosummary::
        :toctree: generated/

        groups
        cluster_means
        loglikelihood
        failure
        component
        mixture
    """

    X: UnivariateFloatArray
    H: MultivariateFloatArray
    families: tuple[ParametricFamily, ...]

    def __init__(
        self,
        X: UnivariateFloatArray,
        H: MultivariateFloatArray,
        families: Sequence[ParametricFamily],
        component_estimator: ComponentEstimator,
        min_relative_width: float,
        *,
        relaxed: bool = False,
    ) -> None:
        self.X = X
        self.H = H
        self.families = tuple(families)
        self._component_estimator = component_estimator
        self._min_relative_width = min_relative_width
        self._relaxed = relaxed
        self._scale = float(np.std(X))
        self._evaluations: dict[tuple[_components.FamilyKey, int], PairEvaluation] = {}

    @property
    def k(self) -> int:
        """int: Number of families, equal to the number of clusters."""

        return len(self.families)

    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the groups of identical families as tuples of family indices. No pair is evaluated."""

        groups: dict[_components.FamilyKey, list[int]] = {}
        for j, family in enumerate(self.families):
            groups.setdefault(_components.family_key(family), []).append(j)
        return tuple(tuple(group) for group in groups.values())

    def cluster_means(self) -> UnivariateFloatArray:
        """Return the read-only means of the clusters. No pair is evaluated."""

        means = self.X @ self.H / self.H.sum(axis=0)
        means.setflags(write=False)
        return means

    def loglikelihood(self, j: int, c: int) -> float:
        """Return the log-likelihood of the pair, or ``-inf`` if it is not finite."""

        value = self._pair(j, c).loglikelihood
        if np.isfinite(value):
            return value
        return -np.inf

    def failure(self, j: int, c: int) -> str | None:
        """Return the reason of the pair with its family and cluster numbers, or ``None`` if the pair is finite."""

        reason = self._pair(j, c).reason
        if reason is None:
            return None
        return f"family {j} ({self.families[j].name}), cluster {c}: {reason}"

    def component(self, j: int, c: int) -> ParametricFamilyDistribution:
        """Return the component of the pair.

        Raises
        ------
        ComponentEstimationError
            If the pair is not estimated.
        """

        component = self._pair(j, c).component
        if component is None:
            raise ComponentEstimationError(self.failure(j, c))
        return component

    def mixture(self, assignment: UnivariateIntArray) -> MixtureModel:
        """Assemble a mixture from the pairs selected by a permutation of clusters.

        Parameters
        ----------
        assignment : UnivariateIntArray
            Permutation of the clusters: family ``j`` gets cluster ``assignment[j]``. It is not checked.

        Returns
        -------
        MixtureModel
            Components in the order of the families; the weights are the fractions of the assigned clusters.

        Raises
        ------
        ComponentEstimationError
            If a selected pair is not estimated.
        """

        components = [self.component(j, int(assignment[j])) for j in range(self.k)]
        weights = self.H.mean(axis=0)[assignment]
        return MixtureModel(components, weights)

    def _pair(self, j: int, c: int) -> PairEvaluation:
        """Record of the pair, evaluating it once if needed."""

        key = (_components.family_key(self.families[j]), c)
        if key not in self._evaluations:
            self._evaluations[key] = evaluate_pair(
                self.X,
                self.H[:, c],
                self.families[j],
                self._component_estimator,
                self._scale,
                self._min_relative_width,
                relaxed=self._relaxed,
            )
        return self._evaluations[key]
