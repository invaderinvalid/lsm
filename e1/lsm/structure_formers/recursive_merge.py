"""Learned recursive merging: start from byte-level units, repeatedly merge
adjacent units when a learned compatibility score exceeds a threshold, up to
`max_merge_depth` rounds. Produces a small tree; only leaf structures at the
final round are returned to keep the E1 interface flat.
"""

import torch
import torch.nn as nn
from .base import Structure, StructureFormer


class RecursiveMergeFormer(StructureFormer):
    def __init__(self, d_model: int = 512, max_merge_depth: int = 3):
        self.max_merge_depth = max_merge_depth
        self.merge_score = nn.Bilinear(d_model, d_model, 1)  # TODO: wire into trainable model

    @property
    def name(self) -> str:
        return "recursive_merge"

    def boundary_probs(self, local_states: torch.Tensor) -> torch.Tensor:
        # Derived post-hoc from final merge boundaries, for metric comparability
        # with the other variants. TODO: implement once forward() is complete.
        raise NotImplementedError

    def forward(self, local_states: torch.Tensor, byte_mask: torch.Tensor) -> list[list[Structure]]:
        # TODO:
        #  1. init units = individual byte states (span width 1)
        #  2. for depth in range(max_merge_depth):
        #       score adjacent pairs with self.merge_score
        #       merge pairs above threshold (pool content, union span)
        #  3. return final unit list as Structures
        raise NotImplementedError
