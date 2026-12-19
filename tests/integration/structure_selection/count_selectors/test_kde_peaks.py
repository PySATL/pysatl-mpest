"""Integration tests of ``KDEPeaksCountSelector`` with the real rules of the bandwidth of the ``kde`` module."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import numpy as np
import pytest
from pysatl_mpest.kde import BandwidthSelector, SheatherJonesSelector, SilvermanSelector
from pysatl_mpest.structure_selection import KDEPeaksCountSelector, StructureSelectionError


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


def _two_components_and_far_point(far_point: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 1.0, 500), rng.normal(5.0, 1.0, 500), [far_point]])


@pytest.mark.parametrize(
    ("far_point", "rule"),
    [
        pytest.param(200.0, SilvermanSelector(), id="200-silverman"),
        pytest.param(200.0, SheatherJonesSelector(), id="200-sheather-jones"),
        pytest.param(1000.0, SilvermanSelector(), id="1000-silverman"),
    ],
)
def test_far_point_adds_one_peak(far_point: float, rule: BandwidthSelector) -> None:
    X = _two_components_and_far_point(far_point)
    expected_k = 3

    assert KDEPeaksCountSelector(rule, max_components=5).select(X).k == expected_k


def test_far_point_with_sheather_jones_undersmooths() -> None:
    # The binned rule gives a bandwidth of about 0.04 here, and the estimate with it has tens of peaks.
    with pytest.raises(StructureSelectionError, match="more than max_components = 5"):
        KDEPeaksCountSelector(SheatherJonesSelector(), max_components=5).select(_two_components_and_far_point(1000.0))
