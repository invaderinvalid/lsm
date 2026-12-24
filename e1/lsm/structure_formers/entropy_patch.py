"""Entropy-based dynamic patching, reproducing the BLT-style mechanism.

Boundaries are placed where next-byte predictive entropy spikes, rather
than at fixed intervals. Used both as an E1 candidate and to sanity-check
the E0 reproduction gate.
"""

import torch
from .base import Structure, StructureFormer


class EntropyPatchFormer(StructureFormer):
    def __init__(self, entropy_threshold="auto", d_model: int = 512):
        self.entropy_threshold = entropy_threshold
        self.d_model = d_model
        self._entropy_head = None  # TODO: small predictive head, trained jointly

    @property
    def name(self) -> str:
        return "entropy_patch"

    def _byte_entropy(self, local_states: torch.Tensor) -> torch.Tensor:
        # TODO: replace with real next-byte entropy from a small LM head.
        raise NotImplementedError

    def forward(self, local_states: torch.Tensor, byte_mask: torch.Tensor) -> list[list[Structure]]:
        entropy = self._byte_entropy(local_states)
        threshold = self._resolve_threshold(entropy)
        # TODO: walk entropy sequence, cut a new span whenever entropy > threshold
        raise NotImplementedError

    def _resolve_threshold(self, entropy: torch.Tensor) -> float:
        if self.entropy_threshold == "auto":
            return float(entropy.mean() + entropy.std())
        return float(self.entropy_threshold)

    def boundary_probs(self, local_states: torch.Tensor) -> torch.Tensor:
        entropy = self._byte_entropy(local_states)
        return torch.sigmoid(entropy - self._resolve_threshold(entropy))
