"""Common interface for all E1 structure-forming candidates.

A "structure" z_i is a learned computational object with:
content, span, uncertainty, importance, relation_state (relation_state is
left as a stub here — it belongs to E2 and is unused until that gate opens).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch


@dataclass
class Structure:
    content: torch.Tensor       # pooled latent content, shape [d_model]
    span: tuple[int, int]       # (start_byte, end_byte), half-open
    uncertainty: torch.Tensor   # scalar, boundary confidence
    importance: torch.Tensor    # scalar, salience for downstream loss weighting


class StructureFormer(ABC):
    """Turns local-mixer states into a variable-length sequence of Structures.

    Implementations must NOT use gold morphology/syntax and must be
    language-agnostic (no hand-written script- or language-specific rules).
    """

    @abstractmethod
    def forward(self, local_states: torch.Tensor, byte_mask: torch.Tensor) -> list[Structure]:
        """
        Args:
            local_states: [batch, seq_len, d_model] output of the local state mixer.
            byte_mask: [batch, seq_len] padding mask.
        Returns:
            One list[Structure] per batch element (ragged; caller pads/batches downstream).
        """
        raise NotImplementedError

    @abstractmethod
    def boundary_probs(self, local_states: torch.Tensor) -> torch.Tensor:
        """Return per-position boundary probability, needed by boundary_stability metric."""
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError
