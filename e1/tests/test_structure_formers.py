"""Unit tests: every StructureFormer variant must satisfy the same contract
regardless of internal mechanism, so E2+ can treat them interchangeably."""

import torch
import pytest
from lsm.structure_formers import FixedPatchFormer


def _dummy_input(batch=2, seq_len=32, d_model=16):
    local_states = torch.randn(batch, seq_len, d_model)
    byte_mask = torch.ones(batch, seq_len)
    return local_states, byte_mask


def test_fixed_patch_covers_full_sequence():
    former = FixedPatchFormer(patch_size=8, d_model=16)
    local_states, byte_mask = _dummy_input()
    structures = former.forward(local_states, byte_mask)
    for batch_structs in structures:
        covered = sum(end - start for start, end in (s.span for s in batch_structs))
        assert covered == local_states.shape[1]


def test_fixed_patch_boundary_probs_shape():
    former = FixedPatchFormer(patch_size=8, d_model=16)
    local_states, _ = _dummy_input()
    probs = former.boundary_probs(local_states)
    assert probs.shape == local_states.shape[:2]


@pytest.mark.parametrize("variant_cls_name", ["EntropyPatchFormer", "SoftBoundaryFormer", "RecursiveMergeFormer"])
def test_spans_are_non_overlapping_and_ordered(variant_cls_name):
    pytest.skip("Enable once each variant's forward() is implemented (currently stubbed).")
