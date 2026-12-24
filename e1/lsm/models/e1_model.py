"""E1 model wrapper: LocalStateMixer -> StructureFormer(variant) -> ByteLMHead.

Deliberately excludes routing, memory, and control modules (E2-E6 gated).
"""

import torch
import torch.nn as nn
from lsm.models.local_state_mixer import LocalStateMixer
from lsm.models.lm_head import ByteLMHead
from lsm.structure_formers.base import StructureFormer


class E1Model(nn.Module):
    def __init__(self, structure_former: StructureFormer, d_model: int = 512, vocab_size: int = 256):
        super().__init__()
        self.mixer = LocalStateMixer(vocab_size=vocab_size, d_model=d_model)
        self.former = structure_former
        self.lm_head = ByteLMHead(d_model=d_model, vocab_size=vocab_size)

    def forward(self, byte_ids: torch.Tensor, byte_mask: torch.Tensor):
        local_states = self.mixer(byte_ids)
        structures = self.former.forward(local_states, byte_mask)
        # TODO: gather per-structure content into a batched tensor and run lm_head;
        # for multi-byte prediction, expand each structure's content back over its span.
        raise NotImplementedError
