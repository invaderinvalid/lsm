"""Unit tests for the E1 metrics — these must be trustworthy before they're
used to decide the E1->E2 gate."""

import math
import torch
from lsm.metrics import bits_per_byte, boundary_stability
from lsm.metrics.generalization import compositional_generalization_ratio, language_parity


def test_bits_per_byte_perfect_prediction_is_near_zero():
    target = torch.tensor([[3, 7]])
    logits = torch.full((1, 2, 256), -1e4)
    logits[0, 0, 3] = 1e4
    logits[0, 1, 7] = 1e4
    mask = torch.ones(1, 2)
    bpb = bits_per_byte(logits, target, mask)
    assert bpb < 1e-3


def test_boundary_stability_identical_inputs_is_one():
    probs = torch.tensor([[0.9, 0.1, 0.9, 0.1]])
    assert math.isclose(boundary_stability(probs, probs), 1.0)


def test_compositional_generalization_ratio_penalizes_unseen_drop():
    assert compositional_generalization_ratio(0.5, 1.0) == 0.5
    assert compositional_generalization_ratio(1.0, 1.0) == 1.0


def test_language_parity_normalizes_to_best_language():
    scores = {"en": 0.9, "hi": 0.6, "ta": 0.3}
    parity = language_parity(scores)
    assert parity["en"] == 1.0
    assert parity["ta"] < parity["hi"] < parity["en"]
