"""Generalization-family metrics (Table: Metrics + Table: Ablations).
These are the metrics that actually decide the E1 gate, since bits/byte
parity alone is necessary but not sufficient (see section 11 stopping rule)."""

import torch


def structural_generalization_efficiency(unseen_score: float, active_flops: float) -> float:
    """SGE = unseen-structure performance / active compute. Primary representation metric."""
    return unseen_score / max(active_flops, 1e-9)


def compositional_generalization_ratio(unseen_combo_score: float, seen_combo_score: float) -> float:
    """Tests reusable structure: ratio close to 1.0 means the model generalizes
    to unseen combinations of familiar components almost as well as to seen ones."""
    return unseen_combo_score / max(seen_combo_score, 1e-9)


def language_parity(per_language_scores: dict[str, float]) -> dict[str, float]:
    """Normalized quality across language/script groups at equal byte compute
    (section 12 Hindi/multilingual stress test; Major Risk: English leakage).
    Returns each language's score normalized against the best-performing language,
    so 1.0 = parity with the strongest language, well below 1.0 flags English-centric bias.
    """
    best = max(per_language_scores.values())
    return {lang: score / best for lang, score in per_language_scores.items()}
