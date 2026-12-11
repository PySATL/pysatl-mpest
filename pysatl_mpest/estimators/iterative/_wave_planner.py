"""Grouping of the M-step optimization blocks into waves of independent blocks."""

# The planner relies on these assumptions; they are not in the docstrings of the strategies:
# - the declared reads of every strategy (STRATEGY_ACCESS) are truthful;
# - strategies do not modify state.H, state.X or the mixture weights;
# - a block writes only the component block.component_id;
# - strategies are deterministic;
# - the set of strategies is closed: MaximizationStrategy is an enum.

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"


from collections.abc import Mapping, Sequence
from enum import Enum, auto
from types import MappingProxyType

from .steps.block import MaximizationStrategy, OptimizationBlock


class _Access(Enum):
    """What a maximization strategy reads from the mixture."""

    OWN_COMPONENT = auto()
    """Reads only the component it updates."""
    ALL_COMPONENTS = auto()
    """Reads every component of the mixture."""


STRATEGY_ACCESS: Mapping[MaximizationStrategy, _Access] = MappingProxyType(
    {
        MaximizationStrategy.QFUNCTION: _Access.OWN_COMPONENT,
        MaximizationStrategy.MOMENTS: _Access.OWN_COMPONENT,
        MaximizationStrategy.OBSERVED_DATA_LIKELIHOOD: _Access.ALL_COMPONENTS,
    }
)
"""Read access of each maximization strategy. Every block writes only its own component."""


def plan_waves(blocks: Sequence[OptimizationBlock]) -> list[list[int]]:
    """Group the optimization blocks into waves whose blocks are computed from one mixture snapshot.

    Running the blocks of one wave in any order gives the same result as running all blocks sequentially
    in list order.

    Parameters
    ----------
    blocks : Sequence[OptimizationBlock]
        Optimization blocks in sequential execution order.

    Returns
    -------
    list[list[int]]
        Block indices grouped by wave, in increasing wave order; the indices within a wave follow the
        order of ``blocks``.
    """

    wave_of = [0] * len(blocks)
    for i, block_i in enumerate(blocks):
        access_i = STRATEGY_ACCESS[block_i.maximization_strategy]
        for a in range(i):
            block_a = blocks[a]
            access_a = STRATEGY_ACCESS[block_a.maximization_strategy]
            same_component = block_a.component_id == block_i.component_id
            # Strict edge: block i reads or writes what block a writes.
            # Block a always writes block_a.component_id; block i reads all
            # components or only block_i.component_id, and always writes
            # block_i.component_id.
            if access_i is _Access.ALL_COMPONENTS or same_component:
                wave_of[i] = max(wave_of[i], wave_of[a] + 1)
            # Non-strict edge: block i writes what block a reads. Block a reads
            # all components or only block_a.component_id; same_component is
            # impossible here because it already implied the strict edge.
            elif access_a is _Access.ALL_COMPONENTS:
                wave_of[i] = max(wave_of[i], wave_of[a])

    waves: list[list[int]] = []
    for index, wave in enumerate(wave_of):
        if wave == len(waves):
            waves.append([index])
        else:
            waves[wave].append(index)
    return waves
