"""Primary quality metric (Table: Metrics, row 1 / gate parity metric).
Standard byte-level cross-entropy in bits, comparable across all variants
and against the E0 baseline regardless of internal structure."""

import math
import torch


def bits_per_byte(logits: torch.Tensor, target_bytes: torch.Tensor, byte_mask: torch.Tensor) -> float:
    """
    Args:
        logits: [batch, seq_len, 256] predicted next-byte distributions.
        target_bytes: [batch, seq_len] ground-truth next byte ids.
        byte_mask: [batch, seq_len] 1 for valid positions.
    Returns:
        Mean bits/byte over valid positions (lower is better).
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(-1, target_bytes.unsqueeze(-1)).squeeze(-1)  # nats
    nll = nll * byte_mask
    mean_nll_nats = nll.sum() / byte_mask.sum().clamp(min=1)
    return float(mean_nll_nats / math.log(2))
