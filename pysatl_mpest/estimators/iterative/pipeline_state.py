"""State container for iterative estimation pipelines."""

__author__ = "Danil Totmyanin, Aleksandra Ri"
__copyright__ = "Copyright (c) 2025 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

from dataclasses import dataclass

from ...core import MixtureModel
from ...typings import MultivariateFloatArray, UnivariateFloatArray


@dataclass
class PipelineState:
    """State container passed between pipeline steps, pruners and breakpointers.

    Parameters
    ----------
    X : UnivariateFloatArray
        Input data sample.
    H : MultivariateFloatArray | None
        Responsibility matrix, where ``H[i, j]`` is the probability that observation ``i`` belongs to
        component ``j``.
    prev_mixture : MixtureModel | None
        Mixture model at the start of the current iteration.
    curr_mixture : MixtureModel
        Current mixture model.
    error : Exception | None
        Failure of a step; it stops the pipeline.
    """

    X: UnivariateFloatArray
    H: MultivariateFloatArray | None
    prev_mixture: MixtureModel | None
    curr_mixture: MixtureModel
    error: Exception | None
