"""Bento Skeleton validation, joint registry, bind pose, and 4-bone weight normalization."""

from slskin_core.bento.bento_profile import BentoProfile
from slskin_core.bento.bento_skeleton import create_test_bento_skeleton
from slskin_core.bento.bind_pose import validate_bind_pose_matrices
from slskin_core.bento.inverse_bind import validate_inverse_bind_matrices
from slskin_core.bento.joint_registry import SL_BENTO_STANDARD_JOINTS, JointRegistry
from slskin_core.bento.skeleton_validator import SkeletonValidationReport, validate_skeleton
from slskin_core.bento.weight_normalizer import normalize_vertex_weights
from slskin_core.bento.weight_processor import WeightProcessingReport, process_skin_weights

__all__ = [
    "BentoProfile",
    "JointRegistry",
    "SL_BENTO_STANDARD_JOINTS",
    "SkeletonValidationReport",
    "WeightProcessingReport",
    "create_test_bento_skeleton",
    "normalize_vertex_weights",
    "process_skin_weights",
    "validate_bind_pose_matrices",
    "validate_inverse_bind_matrices",
    "validate_skeleton",
]
