"""Unit tests of the rule of thumb ``SilvermanSelector`` of the bandwidth of a Gaussian kernel density estimate."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import pytest
from pysatl_mpest.kde import SilvermanSelector


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        # sigma = sqrt(2.5), IQR = 2: the IQR scale is smaller.
        pytest.param([0.0, 1.0, 2.0, 3.0, 4.0], 0.9 * (2.0 / 1.34) * 5 ** (-0.2), id="iqr-smaller"),
        # sigma = sqrt(1/3), IQR = 1: the standard deviation is smaller.
        pytest.param([0.0, 0.0, 1.0, 1.0], 0.9 * (1 / 3) ** 0.5 * 4 ** (-0.2), id="sd-smaller"),
    ],
)
def test_equals_rule_of_thumb_on_hand_computed_sample(sample: list[float], expected: float) -> None:
    assert SilvermanSelector().select(sample) == pytest.approx(expected, rel=1e-12)


# Reference values: R 4.6.2, sprintf('%.17g', bw.nrd0(x)).
@pytest.mark.parametrize(
    ("sample", "r_value"),
    [
        pytest.param(
            [
                9.43,
                5.11,
                9.76,
                0.81,
                6.07,
                3.76,
                8.02,
                1.75,
                8.72,
                5.44,
                9.02,
                4.77,
                4.3,
                7.89,
                9.84,
                3.7,
                9.69,
                9.29,
                1.78,
                6.09,
            ],
            1.463513452115442,
            id="sd-smaller",
        ),
        pytest.param(
            [
                2.4,
                2.34,
                2.38,
                0.28,
                0.09,
                1.45,
                1.41,
                3.12,
                0.08,
                1.05,
                0.07,
                1.09,
                1.73,
                0.39,
                1.23,
                0.15,
                0.09,
                0.32,
                0.9,
                0.41,
                1.25,
                0.22,
                1.84,
                1.23,
                0.66,
            ],
            0.41279608627420394,
            id="iqr-smaller",
        ),
        # IQR = 0: nine of twelve values are equal, the positive standard deviation is used.
        pytest.param([2.0] * 9 + [0.5, 3.25, 4.75], 0.54388635152362574, id="zero-iqr"),
    ],
)
def test_equals_r_bw_nrd0(sample: list[float], r_value: float) -> None:
    assert SilvermanSelector().select(sample) == pytest.approx(r_value, rel=1e-12)


@pytest.mark.parametrize(
    "sample",
    [
        pytest.param([3.0, 3.0], id="exact-zero-deviation"),
        pytest.param([0.1] * 7, id="rounding-noise-deviation"),
    ],
)
def test_rejects_sample_without_spread(sample: list[float]) -> None:
    with pytest.raises(ValueError, match="^X has no spread: all its values are equal"):
        SilvermanSelector().select(sample)
