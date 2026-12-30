"""Checks of the arguments that several modules of the library share."""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import math

import numpy as np
from numpy.typing import ArrayLike
from pysatl_core.families import ParametricFamily, ParametricFamilyRegister

from .typings import IntScalar, Scalar, UnivariateFloatArray


def check_positive_int(value: object, name: str) -> int:
    """Return ``value`` as ``int`` if it is a positive integer and not a ``bool``, else raise ``ValueError``."""

    if isinstance(value, bool) or not isinstance(value, IntScalar) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")

    return int(value)


def check_positive_float(value: object, name: str) -> float:
    """Return ``value`` as ``float`` if it is a positive finite real number, else raise.

    Raises
    ------
    TypeError
        If ``value`` is a ``bool`` or not a real number.
    ValueError
        If ``value`` is NaN, infinite or not positive.
    """

    if isinstance(value, bool) or not isinstance(value, Scalar):
        raise TypeError(f"{name} must be a real number, got {value!r}.")

    check_positive_finite(value, name)

    return float(value)


def check_positive_finite(value: Scalar, name: str) -> None:
    """Raise ``ValueError`` if a number is NaN, infinite or not positive; the type is not checked."""

    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")


def check_finite_1d(values: ArrayLike, name: str) -> UnivariateFloatArray:
    """Return a read-only one-dimensional ``float64`` copy of finite values, else raise ``ValueError``.

    An empty array is accepted.
    """

    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got an array of shape {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")

    return array


def check_registered_family(value: object, name: str) -> ParametricFamily:
    """Return ``value`` if it is a family from the register, else raise.

    Raises
    ------
    TypeError
        If ``value`` is not a ``ParametricFamily``.
    ValueError
        If ``value`` is a view of a family or is not registered.
    """

    if not isinstance(value, ParametricFamily):
        raise TypeError(f"{name} must be a ParametricFamily, got {type(value).__name__}.")
    if not ParametricFamilyRegister.contains(value.name) or ParametricFamilyRegister.get(value.name) is not value:
        raise ValueError(f"{name} must be a registered family; {value.name} is a view or is not registered.")

    return value
