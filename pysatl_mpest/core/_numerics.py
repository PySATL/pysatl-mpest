"""
Internal module with numerical constants shared by `estimators` and `initializers`.

`NUMERICAL_TOLERANCE` is an absolute threshold at or below which M-step strategies treat a quantity
as zero in their closed-form updates and leave the parameter unchanged. `RELATIVE_WIDTH_TOLERANCE`
is the fraction of the standard deviation of the whole sample against which the interquartile width
of a component is compared; the degeneracy check of the initializer uses it. Modules import the
names themselves so that tests can replace either constant on a single module.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


NUMERICAL_TOLERANCE = 1e-9

RELATIVE_WIDTH_TOLERANCE = 1e-6
"""Fraction of the sample spread at or below which the interquartile width of a component counts as degenerate."""
