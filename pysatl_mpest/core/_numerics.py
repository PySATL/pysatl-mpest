"""
Internal module with numerical constants shared by `estimators` and `initializers`.

`NUMERICAL_TOLERANCE` is an absolute threshold at or below which the M-step treats the total
responsibility of a component as zero and does not update the component. `RELATIVE_WIDTH_TOLERANCE`
is a fraction of the standard deviation of the sample: the degeneracy check of the initializer
rejects a component whose interquartile width is not wider than this fraction of it, and the
closed-form M-step does not let a component become narrower than it. `NORMAL_IQR` and
`EXPONENTIAL_IQR` convert the interquartile width into the parameter of the closed-form M-step.
Modules import the names themselves so that tests can replace a constant on a single module.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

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
