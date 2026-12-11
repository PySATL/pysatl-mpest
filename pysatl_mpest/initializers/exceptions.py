"""Errors of the initializers."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


class InitializationError(Exception):
    """An initializer could not build a starting mixture from this partition of the sample.

    Another partition may succeed. This class is not a :class:`ValueError`: errors of the input and of the configuration
    are.
    """


class ComponentEstimationError(InitializationError):
    """The parameters of a component cannot be estimated from a cluster.

    The cluster is too small, or the estimate is invalid or degenerate. When clusters are matched to families, the pair
    of that family and that cluster becomes impossible.
    """
