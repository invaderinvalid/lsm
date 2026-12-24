from .bits_per_byte import bits_per_byte
from .flops import activated_flops
from .boundary_stability import boundary_stability
from .generalization import (
    structural_generalization_efficiency,
    compositional_generalization_ratio,
    language_parity,
)

ALL_METRICS = {
    "bits_per_byte": bits_per_byte,
    "activated_flops": activated_flops,
    "boundary_stability": boundary_stability,
    "structural_generalization_efficiency": structural_generalization_efficiency,
    "compositional_generalization_ratio": compositional_generalization_ratio,
    "language_parity": language_parity,
}
