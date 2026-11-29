"""
Internal module with numerical constants shared by `estimators` and `initializers`.

`NUMERICAL_TOLERANCE` is an absolute threshold at or below which the M-step treats the total
responsibility of a component as zero and does not update the component. `RELATIVE_WIDTH_TOLERANCE`
is a fraction of the standard deviation of the sample: the degeneracy check of the initializer
rejects a component whose interquartile width is not wider than this fraction, and the closed-form
M-step does not let a component become narrower than it. Modules import the names themselves so
that tests can replace either constant on a single module.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


NUMERICAL_TOLERANCE = 1e-9

RELATIVE_WIDTH_TOLERANCE = 1e-6
"""Fraction of the sample spread at or below which the interquartile width of a component counts as degenerate."""
