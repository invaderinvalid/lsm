"""Activated-FLOPs accounting, used to hold compute constant across variants
so quality differences aren't confounded by "more compute wins" (Table: Metrics,
row "Matched-compute quality"; Major Risk: Scale confounds)."""

from dataclasses import dataclass


@dataclass
class FlopCounter:
    """Accumulates active FLOPs during a forward pass.

    Register forward hooks on Linear/Conv modules that are actually
    exercised (i.e., for sparse/variable-length structure formers, count
    only the FLOPs spent on the structures actually produced, not a dense
    upper bound). TODO: wire hooks in training/loop.py.
    """
    total_flops: int = 0

    def add(self, n: int) -> None:
        self.total_flops += n

    def reset(self) -> None:
        self.total_flops = 0


def activated_flops(counter: FlopCounter) -> int:
    return counter.total_flops
