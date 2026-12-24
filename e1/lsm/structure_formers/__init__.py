from .base import Structure, StructureFormer
from .fixed_patch import FixedPatchFormer
from .entropy_patch import EntropyPatchFormer
from .soft_boundary import SoftBoundaryFormer
from .recursive_merge import RecursiveMergeFormer

REGISTRY = {
    "fixed_patch": FixedPatchFormer,
    "entropy_patch": EntropyPatchFormer,
    "soft_boundary": SoftBoundaryFormer,
    "recursive_merge": RecursiveMergeFormer,
}
