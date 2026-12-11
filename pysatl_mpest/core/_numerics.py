"""
Internal module with numerical constants shared by `estimators` and `initializers`.

`NUMERICAL_TOLERANCE` is an absolute threshold at or below which the M-step treats the total
responsibility of a component as zero and does not update the component. `RELATIVE_WIDTH_TOLERANCE`
is a fraction of the standard deviation of the sample: the degeneracy check of the initializer
rejects a component whose interquartile width is not wider than this fraction of it, and the
closed-form M-step does not let a component become narrower than it. `NORMAL_IQR` and
`EXPONENTIAL_IQR` convert the interquartile width into the parameter of the closed-form M-step.
Modules import the names themselves so that tests can replace a constant on a single module.
`check_min_relative_width` validates the user-supplied coefficient of the minimal relative width of a component.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import math

import numpy as np
from scipy import stats

NUMERICAL_TOLERANCE = 1e-9

RELATIVE_WIDTH_TOLERANCE = 1e-6
"""Fraction of the standard deviation of the sample at or below which the interquartile width of a component counts
as degenerate."""

NORMAL_IQR = float(2 * stats.norm.ppf(0.75))
"""Interquartile range of the standard normal distribution: the width of ``Normal`` is ``NORMAL_IQR * sigma``."""

EXPONENTIAL_IQR = float(np.log(3))
"""Interquartile range of the standard exponential distribution: the width of ``Exponential`` is
``EXPONENTIAL_IQR / lambda_``."""


def check_min_relative_width(value: float) -> float:
    """Validate the coefficient ``c`` of the minimal relative width of a mixture component.

    The coefficient sets the smallest admissible interquartile width of a component as a fraction of the standard
    deviation of the sample. Estimators and initializers take it as a parameter, so the check guards the entry point
    of every such value: a non-numeric, non-finite or non-positive coefficient would silently disable the bound or
    make it meaningless.

    Parameters
    ----------
    value : float
        The coefficient ``c`` to check. Integers and NumPy real scalars are accepted; ``bool`` is rejected.

    Returns
    -------
    float
        The same value converted to a Python ``float``.

    Raises
    ------
    TypeError
        If ``value`` is a ``bool`` or is not an instance of ``int``, ``float``, ``np.integer`` or ``np.floating``.
    ValueError
        If ``value`` is NaN, infinite, or less than or equal to zero.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"min_relative_width must be a real number, got {value!r}.")

    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"min_relative_width must be a finite positive number, got {value!r}.")

    return result
