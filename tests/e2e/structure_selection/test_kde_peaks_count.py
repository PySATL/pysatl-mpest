"""End-to-end scenarios of the number of components by the peaks of a kernel density estimate (STRUC-24)."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import pytest
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.kde import BandwidthSelector, SheatherJonesSelector, SilvermanSelector
from pysatl_mpest.structure_selection import KDEPeaksCountSelector

from tests.helpers.families import family


def _mixture(means: tuple[float, ...]) -> MixtureModel:
    normal = family(FamilyName.NORMAL)
    return MixtureModel([normal(mu=mu, sigma=1) for mu in means])


@pytest.mark.parametrize(
    ("means", "n"),
    [
        pytest.param((0.0, 10.0), 600, id="two-components"),
        pytest.param((-10.0, 0.0, 10.0), 900, id="three-components"),
        pytest.param((-15.0, -5.0, 5.0, 15.0), 1000, id="four-components"),
    ],
)
@pytest.mark.parametrize(
    "rule",
    [
        pytest.param(SilvermanSelector(), id="silverman"),
        pytest.param(SheatherJonesSelector(), id="sheather-jones"),
    ],
)
def test_counts_well_separated_components(means: tuple[float, ...], n: int, rule: BandwidthSelector) -> None:
    X = _mixture(means).generate(n, random_state=42)

    result = KDEPeaksCountSelector(rule, max_components=5).select(X, random_state=42)

    assert result.k == len(means)


def test_far_point_does_not_break_the_count() -> None:
    X = np.append(_mixture((0.0, 10.0)).generate(600, random_state=42), 1000.0)

    result = KDEPeaksCountSelector(SilvermanSelector(), max_components=5).select(X, random_state=42)

    assert result.k == len((0.0, 10.0)) + 1
