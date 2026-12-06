"""Test Bento skeleton builder (explicitly marked skeleton_type='test')."""

from __future__ import annotations

from slskin_core.mesh.skeleton import SkeletonHierarchy, SkeletonJoint


def create_test_bento_skeleton() -> SkeletonHierarchy:
    """Create a minimal test head/neck/face Bento skeleton for local testing."""
    return SkeletonHierarchy(
        skeleton_type="test",
        up_axis="Z_UP",
        joints=[
            SkeletonJoint(name="mPelvis", parent_name=None),
            SkeletonJoint(name="mTorso", parent_name="mPelvis"),
            SkeletonJoint(name="mChest", parent_name="mTorso"),
            SkeletonJoint(name="mNeck", parent_name="mChest"),
            SkeletonJoint(name="mHead", parent_name="mNeck"),
            SkeletonJoint(name="mFaceRoot", parent_name="mHead"),
            SkeletonJoint(name="mFaceJaw", parent_name="mFaceRoot"),
            SkeletonJoint(name="mFaceNoseBase", parent_name="mFaceRoot"),
        ],
    )
