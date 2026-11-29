"""Helpers for building mixtures of scripted components in tests."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from typing import cast

from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamilyDistribution
from pysatl_mpest.core import MixtureModel

from tests.mocks.distributions import ScriptedLpdfDistribution


def scripted_lpdf_mixture(*lpdf_columns: ArrayLike, weights: ArrayLike | None = None) -> MixtureModel:
    """A mixture whose components return the given log-densities, one column per component."""

    components = [cast(ParametricFamilyDistribution, ScriptedLpdfDistribution(column)) for column in lpdf_columns]
    return MixtureModel(components, weights=weights)
