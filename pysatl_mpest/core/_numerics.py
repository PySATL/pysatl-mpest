"""Numerical constants shared by `estimators` and `initializers`, and validation of a positive coefficient."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import math

import numpy as np
from scipy import stats

# Modules import these names themselves, so that tests can replace a constant on a single module.
NUMERICAL_TOLERANCE = 1e-9
"""Absolute total responsibility at or below which the M-step does not update a component."""

RELATIVE_WIDTH_TOLERANCE = 1e-6
"""Fraction of the standard deviation of the sample at or below which the interquartile width of a component counts
as degenerate."""

NORMAL_IQR = float(2 * stats.norm.ppf(0.75))
"""Interquartile range of the standard normal distribution: the width of ``Normal`` is ``NORMAL_IQR * sigma``."""

EXPONENTIAL_IQR = float(np.log(3))
"""Interquartile range of the standard exponential distribution: the width of ``Exponential`` is
``EXPONENTIAL_IQR / lambda_``."""


def check_positive_float(value: float, name: str) -> float:
    """Return ``value`` as ``float`` if it is a finite positive real number, else raise.

    Raises
    ------
    TypeError
        If ``value`` is a ``bool`` or not a real number.
    ValueError
        If ``value`` is NaN, infinite or not positive.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {value!r}.")

    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}.")

    return result
