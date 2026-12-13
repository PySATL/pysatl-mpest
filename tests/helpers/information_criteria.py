"""Helpers for building mixtures of the information criteria tests."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel

from tests.helpers.estimator_data import exponential, normal
from tests.helpers.families import family


def normal_exponential_mixture() -> MixtureModel:
    """A mixture ``0.6 N(0, 1) + 0.4 Exp(1)`` with four free parameters."""

    return MixtureModel([normal(0.0, 1.0), exponential(1.0)], weights=[0.6, 0.4])


def fixed_sigma_mixture() -> MixtureModel:
    """A mixture ``0.6 N(0, sigma=1) + 0.4 Exp(1)`` with three free parameters."""

    fixed_sigma_normal = family(FamilyName.NORMAL).view(sigma=1.0)(mu=0.0)
    return MixtureModel([fixed_sigma_normal, exponential(1.0)], weights=[0.6, 0.4])


def single_exponential_mixture() -> MixtureModel:
    """A mixture ``Exp(2)`` with one free parameter."""

    return MixtureModel([exponential(2.0)])
