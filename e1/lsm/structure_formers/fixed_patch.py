"""Control baseline: non-adaptive fixed-width byte patches.

Exists purely to give E1 a floor — if learned formers can't beat this,
the structure-learning hypothesis (H1) is already in trouble.
"""

import torch
from .base import Structure, StructureFormer


class FixedPatchFormer(StructureFormer):
    def __init__(self, patch_size: int = 8, d_model: int = 512):
        self.patch_size = patch_size
        self.d_model = d_model

    @property
    def name(self) -> str:
        return "fixed_patch"

    def forward(self, local_states: torch.Tensor, byte_mask: torch.Tensor) -> list[list[Structure]]:
        batch, seq_len, _ = local_states.shape
        out: list[list[Structure]] = []
        for b in range(batch):
            valid_len = int(byte_mask[b].sum().item())
            structs = []
            for start in range(0, valid_len, self.patch_size):
                end = min(start + self.patch_size, valid_len)
                pooled = local_states[b, start:end].mean(dim=0)
                structs.append(Structure(
                    content=pooled,
                    span=(start, end),
                    uncertainty=torch.tensor(0.0),   # fixed patches are "certain" by construction
                    importance=torch.tensor(1.0),
                ))
            out.append(structs)
        return out

    def boundary_probs(self, local_states: torch.Tensor) -> torch.Tensor:
        seq_len = local_states.shape[1]
        probs = torch.zeros(local_states.shape[0], seq_len)
        probs[:, self.patch_size - 1 :: self.patch_size] = 1.0
        return probs
