"""Shared train/eval step, identical across all E1 variants so the only
thing that differs between runs is which StructureFormer is plugged in."""

import torch
from lsm.metrics import bits_per_byte
from lsm.metrics.flops import FlopCounter


def train_step(model, batch, optimizer, flop_counter: FlopCounter) -> dict:
    optimizer.zero_grad()
    logits = model(batch["byte_ids"], batch["byte_mask"])  # TODO: once E1Model.forward is implemented
    loss = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), batch["target_bytes"], reduction="none"
    )
    loss = (loss * batch["byte_mask"]).sum() / batch["byte_mask"].sum().clamp(min=1)
    loss.backward()
    optimizer.step()
    return {
        "loss": float(loss),
        "bits_per_byte": bits_per_byte(logits, batch["target_bytes"], batch["byte_mask"]),
        "activated_flops": flop_counter.total_flops,
    }


@torch.no_grad()
def eval_step(model, batch) -> dict:
    logits = model(batch["byte_ids"], batch["byte_mask"])
    return {"bits_per_byte": bits_per_byte(logits, batch["target_bytes"], batch["byte_mask"])}
