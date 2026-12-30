"""Numerical constants shared by `estimators` and `initializers`."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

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
