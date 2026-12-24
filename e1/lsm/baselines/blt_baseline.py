"""E0 reproduction target: Byte Latent Transformer-style baseline
(Pagnoni et al., 2024). Used only as the parity bar for the E1 gate —
not modified during E1.
"""

import torch.nn as nn


class BLTBaseline(nn.Module):
    def __init__(self, d_model: int = 512, n_layers: int = 12):
        super().__init__()
        # TODO: reproduce entropy-patch encoder + latent transformer + decoder
        # per public BLT description; keep hyperparameters matched to E1 variants.
        raise NotImplementedError("Reproduce before trusting any E1 comparison (E0 gate).")
