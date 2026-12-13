"""Integration tests of ``KDEPeaksCountSelector`` with the real rules of the bandwidth of the ``kde`` module."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import pytest
from pysatl_mpest.kde import BandwidthSelector, SheatherJonesSelector, SilvermanSelector
from pysatl_mpest.structure_selection import KDEPeaksCountSelector


def _three_components() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(-10.0, 1.0, 300), rng.normal(0.0, 1.0, 300), rng.normal(10.0, 1.0, 300)])


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param(SilvermanSelector(), id="silverman"),
        pytest.param(SheatherJonesSelector(), id="sheather-jones"),
    ],
)
def test_rule_gives_the_count_of_its_bandwidth(rule: BandwidthSelector) -> None:
    X = _three_components()

    by_rule = KDEPeaksCountSelector(rule, max_components=5).select(X).k
    by_number = KDEPeaksCountSelector(rule.select(X), max_components=5).select(X).k

    assert by_rule == by_number
