"""Learned soft-boundary structure former — the primary H1 candidate.

A small boundary-scoring network predicts p(boundary | position). Spans
between predicted boundaries are pooled into Structures. Boundary decisions
are differentiable via a straight-through / Gumbel relaxation at train time
and hard thresholding at eval time.
"""

import torch
import torch.nn as nn
from .base import Structure, StructureFormer


class SoftBoundaryFormer(StructureFormer):
    def __init__(self, d_model: int = 512, min_span: int = 1, max_span: int = 64):
        self.min_span = min_span
        self.max_span = max_span
        self.boundary_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )  # TODO: register as part of the trainable model, not floating here

    @property
    def name(self) -> str:
        return "soft_boundary"

    def boundary_probs(self, local_states: torch.Tensor) -> torch.Tensor:
        logits = self.boundary_head(local_states).squeeze(-1)  # [batch, seq_len]
        return torch.sigmoid(logits)

    def forward(self, local_states: torch.Tensor, byte_mask: torch.Tensor) -> list[list[Structure]]:
        probs = self.boundary_probs(local_states)
        batch = local_states.shape[0]
        out: list[list[Structure]] = []
        for b in range(batch):
            valid_len = int(byte_mask[b].sum().item())
            cuts = self._select_cuts(probs[b, :valid_len])
            structs = []
            start = 0
            for cut in cuts + [valid_len]:
                end = max(cut, start + self.min_span)
                end = min(end, valid_len)
                if end <= start:
                    continue
                pooled = local_states[b, start:end].mean(dim=0)
                span_prob = probs[b, start:end]
                structs.append(Structure(
                    content=pooled,
                    span=(start, end),
                    uncertainty=1.0 - span_prob.max(),
                    importance=span_prob.mean(),
                ))
                start = end
            out.append(structs)
        return out

    def _select_cuts(self, probs_1d: torch.Tensor) -> list[int]:
        # TODO: replace hard threshold with straight-through Gumbel sampling at train time
        cuts = (probs_1d > 0.5).nonzero(as_tuple=True)[0].tolist()
        # enforce max_span by inserting forced cuts if candidates are too sparse
        return cuts
