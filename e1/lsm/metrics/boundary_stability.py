"""Boundary stability: how consistent are predicted structure boundaries
under small, meaning-preserving input perturbations (e.g. whitespace/case
noise, non-semantic byte jitter). A structure-forming mechanism that
degenerates into either raw bytes or one giant span (Major Risk: Boundary
collapse) will score poorly here even if bits/byte looks fine."""

import torch


def boundary_stability(probs_clean: torch.Tensor, probs_perturbed: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Args:
        probs_clean: [batch, seq_len] boundary_probs() on unperturbed input.
        probs_perturbed: [batch, seq_len] boundary_probs() on perturbed input,
            aligned to the same original byte positions.
        threshold: probability cutoff defining a "hard" boundary.
    Returns:
        Mean IoU of boundary sets between clean and perturbed runs (0..1, higher is better).
    """
    clean_bounds = probs_clean > threshold
    pert_bounds = probs_perturbed > threshold
    intersection = (clean_bounds & pert_bounds).sum(dim=-1).float()
    union = (clean_bounds | pert_bounds).sum(dim=-1).clamp(min=1).float()
    return float((intersection / union).mean())
