"""GNM-triangle-bound multi-expression 3DGS head generation backend (Apple Silicon MPS / CUDA / CPU)."""

from splattie.methods.gnm_bound.bundle import (
    DEFAULT_GNM_STATES_HEAD,
    GNM_BOUND_HEAD_RIG,
    build_gnm_bone_tree,
    bundle_gnm_bound_head,
)
from splattie.methods.gnm_bound.method import GNMBoundHeadMethod

__all__ = [
    "DEFAULT_GNM_STATES_HEAD",
    "GNM_BOUND_HEAD_RIG",
    "GNMBoundHeadMethod",
    "build_gnm_bone_tree",
    "bundle_gnm_bound_head",
]
