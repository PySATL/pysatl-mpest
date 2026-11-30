"""
Initializers build a starting :class:`~pysatl_mpest.core.MixtureModel` from a sample and a list of component families.

The package exports the base :class:`Initializer`, the cluster initializer
:class:`ClusterInitializer` with its role contracts :class:`Partitioner`, :class:`ComponentEstimator` and
:class:`Matcher` and the protocol :class:`ComponentTable`, the errors, the partitioning methods
:class:`KMeansPartitioner`, :class:`QuantilePartitioner`, :class:`RandomCentersPartitioner` and
:class:`SklearnPartitioner`, the component estimators :class:`MLEComponentEstimator` and
:class:`MomentsComponentEstimator`, and the matchers :class:`HungarianMatcher` and :class:`IdentityMatcher`.
:class:`SklearnPartitioner` needs scikit-learn, an optional dependency installed with
``pip install pysatl-mpest[sklearn]``; the rest of the package works without it. The wrapper
:class:`MultiStartInitializer` repeats another initializer and keeps the best start, and
:class:`RefiningInitializer` improves a start with a mixture estimator of :mod:`pysatl_mpest.estimators`, the only
dependency of the package on the estimators. The facade :class:`MultiStartRefiningInitializer` combines both:
every run of the multistart refines its start with the estimator.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from .cluster import (
    ComponentEstimator,
    ComponentTable,
    HungarianMatcher,
    IdentityMatcher,
    KMeansPartitioner,
    Matcher,
    MLEComponentEstimator,
    MomentsComponentEstimator,
    Partitioner,
    QuantilePartitioner,
    RandomCentersPartitioner,
    SklearnPartitioner,
)
from .cluster_initializer import ClusterInitializer
from .exceptions import ComponentEstimationError, InitializationError
from .initializer import Initializer
from .multi_start import MultiStartInitializer
from .multi_start_refining import MultiStartRefiningInitializer
from .refining import RefiningInitializer

__all__ = [
    "ClusterInitializer",
    "ComponentEstimationError",
    "ComponentEstimator",
    "ComponentTable",
    "HungarianMatcher",
    "IdentityMatcher",
    "InitializationError",
    "Initializer",
    "KMeansPartitioner",
    "MLEComponentEstimator",
    "Matcher",
    "MomentsComponentEstimator",
    "MultiStartInitializer",
    "MultiStartRefiningInitializer",
    "Partitioner",
    "QuantilePartitioner",
    "RandomCentersPartitioner",
    "RefiningInitializer",
    "SklearnPartitioner",
]
