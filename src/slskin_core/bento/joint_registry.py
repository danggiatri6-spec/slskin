"""Standard SL Bento joint names registry (distinguishing official vs test)."""

from __future__ import annotations

SL_BENTO_STANDARD_JOINTS = (
    "mPelvis",
    "mTorso",
    "mChest",
    "mNeck",
    "mHead",
    "mFaceRoot",
    "mFaceJaw",
    "mFaceChin",
    "mFaceNoseBase",
    "mFaceNoseCenter",
    "mFaceLipUpperCenter",
    "mFaceLipLowerCenter",
    "mFaceEyeAltLeft",
    "mFaceEyeAltRight",
    "mFaceEyebrowOuterLeft",
    "mFaceEyebrowOuterRight",
    "mCollarLeft",
    "mShoulderLeft",
    "mElbowLeft",
    "mWristLeft",
    "mCollarRight",
    "mShoulderRight",
    "mElbowRight",
    "mWristRight",
)


class JointRegistry:
    def __init__(self, known_joints: tuple[str, ...] = SL_BENTO_STANDARD_JOINTS) -> None:
        self._known = set(known_joints)

    def is_standard_bento_joint(self, name: str) -> bool:
        return name in self._known
