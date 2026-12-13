"""Unit tests of the Sheather-Jones bandwidth rule ``SheatherJonesSelector`` of a Gaussian kernel density estimate."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from collections.abc import Callable

import numpy as np
import pytest
from pysatl_mpest.kde import SheatherJonesSelector, sheather_jones


def _normal_200() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.0, 1.0, 200)


def _bimodal_1000() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 1.0, 600), rng.normal(4.0, 1.0, 400)])


def _skewed_300() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.lognormal(0.0, 1.0, 300)


def _repeated_800() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.round(rng.normal(10.0, 2.0, 800), 1)


def _separated_200() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(0.0, 0.1, 100), rng.normal(50.0, 0.1, 100)])


def _small_10() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.0, 1.0, 10)


def _two_points() -> np.ndarray:
    return np.array([0.0, 1.0])


def _zero_iqr_12() -> np.ndarray:
    return np.array([2.0] * 9 + [0.5, 3.25, 4.75])


# Reference values: R 4.6.2, bw.SJ(x, method = "ste", tol = 1e-14), printed with sprintf("%.17g", ...).
# The samples were passed to R through a file with 17 significant digits.
# zero-iqr: R fails on this sample ("sample is too sparse to find TD"); the value is that of a copy of
# stats:::bw.SJ with scale <- if (IQR(x) > 0) min(sd(x), IQR(x)/1.349) else sd(x).
@pytest.mark.parametrize(
    ("make_sample", "r_value"),
    [
        pytest.param(_normal_200, 0.34462943616147723, id="normal"),
        pytest.param(_bimodal_1000, 0.29417646399595154, id="bimodal"),
        pytest.param(_skewed_300, 0.14559866236523797, id="skewed"),
        pytest.param(_repeated_800, 0.52114746907250875, id="repeated"),
        pytest.param(_separated_200, 0.47732202082613201, id="separated"),
        pytest.param(_small_10, 0.73566797474106771, id="small"),
        pytest.param(_two_points, 0.11639534425427429, id="two-points"),
        pytest.param(_zero_iqr_12, 0.1245325772848692, id="zero-iqr"),
    ],
)
def test_equals_r_bw_sj(make_sample: Callable[[], np.ndarray], r_value: float) -> None:
    assert SheatherJonesSelector().select(make_sample()) == pytest.approx(r_value, rel=1e-10)


@pytest.mark.parametrize(
    ("make_sample", "factor"),
    [
        pytest.param(_bimodal_1000, 2.0**-30, id="bimodal-tiny"),
        pytest.param(_bimodal_1000, 2.0**30, id="bimodal-huge"),
        pytest.param(_separated_200, 2.0**-30, id="separated-tiny"),
        pytest.param(_separated_200, 2.0**30, id="separated-huge"),
    ],
)
def test_scales_with_the_sample(make_sample: Callable[[], np.ndarray], factor: float) -> None:
    X = make_sample()
    selector = SheatherJonesSelector()

    assert selector.select(factor * X) == pytest.approx(factor * selector.select(X), rel=1e-10)


@pytest.mark.parametrize(
    "sample",
    [
        pytest.param([3.0, 3.0], id="all-equal"),
        pytest.param([0.1] * 7, id="rounding-noise-deviation"),
    ],
)
def test_rejects_sample_without_spread(sample: list[float]) -> None:
    with pytest.raises(ValueError, match="^X has no spread: all its values are equal"):
        SheatherJonesSelector().select(sample)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "sample",
    [
        pytest.param([0.0, 5e-324], id="subnormal-spread"),
        pytest.param([1e300, -1e300, 0.0], id="huge-values"),
    ],
)
def test_rejects_degenerate_sample_without_numpy_warnings(sample: list[float]) -> None:
    with pytest.raises(ValueError, match="^The Sheather-Jones equation has no root"):
        SheatherJonesSelector().select(sample)


def test_rejects_sample_when_expansions_of_the_search_interval_run_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sheather_jones, "_MAX_EXPANSIONS", 0)

    with pytest.raises(
        ValueError,
        match=r"^The Sheather-Jones equation has no root in the search interval after 0 expansions\.$",
    ):
        SheatherJonesSelector().select(_small_10())


def test_expands_the_search_interval_up_to_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    # The sample needs one expansion of the search interval; a limit of one expansion is enough.
    monkeypatch.setattr(sheather_jones, "_MAX_EXPANSIONS", 1)

    assert SheatherJonesSelector().select(_small_10()) == pytest.approx(0.73566797474106771, rel=1e-10)
