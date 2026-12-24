"""Local State Mixer — first block in the LSM pipeline (raw bytes -> local
continuous states), shared unchanged across all E1 variants so comparisons
isolate the structure-forming stage."""

import torch
import torch.nn as nn


class LocalStateMixer(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 512, n_conv_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)  # raw byte embedding, no BPE
        self.convs = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2) for _ in range(n_conv_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(byte_ids).transpose(1, 2)  # [batch, d_model, seq_len]
        for conv in self.convs:
            x = x + torch.relu(conv(x))
        x = x.transpose(1, 2)  # [batch, seq_len, d_model]
        return self.norm(x)
