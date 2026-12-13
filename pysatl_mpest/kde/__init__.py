"""Gaussian kernel density estimate of a univariate sample and the rules that choose its bandwidth."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .bandwidth_selector import BandwidthSelector
from .density import gaussian_kde_density
from .sheather_jones import SheatherJonesSelector
from .silverman import SilvermanSelector

__all__ = ["BandwidthSelector", "SheatherJonesSelector", "SilvermanSelector", "gaussian_kde_density"]
