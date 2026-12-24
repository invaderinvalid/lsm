"""Surface prediction head (next-byte / multi-byte), shared across variants.
Corresponds to L_surface in the training-objective (section 8); L_structure
is added on top by whichever StructureFormer is active."""

import torch
import torch.nn as nn


class ByteLMHead(nn.Module):
    def __init__(self, d_model: int = 512, vocab_size: int = 256):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, structure_content: torch.Tensor) -> torch.Tensor:
        return self.proj(structure_content)
