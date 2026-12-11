"""Finite mixture models of continuous distributions from pysatl-core: estimation and sampling.

Importing this package registers the built-in families of `pysatl-core`.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from pysatl_core.families import configure_families_register

configure_families_register()
