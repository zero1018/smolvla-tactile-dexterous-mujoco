from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MANO_FINGERS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "little": (0, 17, 18, 19, 20),
}
GAIA20_ACTUATED_FROM_PHYSICAL = np.array(
    [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18],
    dtype=np.int64,
)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u = a - b
    v = c - b
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom < 1e-8:
        return 0.0
    return float(np.arccos(np.clip(np.dot(u, v) / denom, -1.0, 1.0)))


@dataclass(frozen=True)
class RetargetResult:
    hand_joint_targets: np.ndarray
    actuated_joint_targets: np.ndarray
    wrist_transform: np.ndarray
    residual: float


class ManoToProxyHandRetargeter:
    """Geometry-only MANO retargeter for the official Gaia Hand 20 joint order."""

    def __init__(self) -> None:
        self.joint_low = np.array(
            [
                -0.6981, -1.0472, 0, 0,
                -0.6981, 0, 0, 0,
                -0.5236, 0, 0, 0,
                -0.3491, 0, 0, 0,
                0, 0, 0, 0,
            ],
            dtype=np.float64,
        )
        self.joint_high = np.array(
            [
                0.6981, 1.5708, 1.5708, 1.5708,
                0.3491, 1.5708, 1.5708, 1.5708,
                0.5236, 1.5708, 1.5708, 1.5708,
                0.6109, 1.5708, 1.5708, 1.5708,
                0.6981, 1.5708, 1.5708, 1.5708,
            ],
            dtype=np.float64,
        )

    def retarget(
        self,
        landmarks_3d: np.ndarray,
        wrist_transform: np.ndarray,
    ) -> RetargetResult:
        landmarks = np.asarray(landmarks_3d, dtype=np.float64)
        if landmarks.shape != (21, 3):
            raise ValueError(f"expected 21x3 MANO landmarks, got {landmarks.shape}")
        if not np.all(np.isfinite(landmarks)):
            raise ValueError("MANO landmarks contain non-finite values")
        wrist = np.asarray(wrist_transform, dtype=np.float64)
        if wrist.shape != (4, 4):
            raise ValueError(f"expected 4x4 wrist transform, got {wrist.shape}")

        targets = np.zeros(20, dtype=np.float64)
        palm_axis = landmarks[9] - landmarks[0]
        palm_norm = float(np.linalg.norm(palm_axis))
        degenerate_palm = palm_norm < 1e-8
        if not degenerate_palm:
            palm_axis /= palm_norm
        residuals: list[float] = []
        for finger_index, indices in enumerate(MANO_FINGERS.values()):
            points = landmarks[list(indices)]
            direction = points[1] - points[0]
            direction /= max(np.linalg.norm(direction), 1e-8)
            spread = (
                0.0
                if degenerate_palm
                else np.arctan2(
                    np.dot(np.cross(palm_axis, direction), wrist[:3, 2]),
                    np.dot(palm_axis, direction),
                )
            )
            bends = [
                np.pi - _angle(points[i - 1], points[i], points[i + 1])
                for i in range(1, 4)
            ]
            offset = 4 * finger_index
            targets[offset] = spread
            targets[offset + 1 : offset + 4] = bends
            residuals.append(float(np.std(bends)))
        clipped = np.clip(targets, self.joint_low, self.joint_high)
        for offset in (4, 8, 12, 16):
            clipped[offset + 3] = clipped[offset + 2]
        clipping_penalty = float(np.mean(np.abs(targets - clipped)))
        degeneracy_penalty = 1.0 if degenerate_palm else 0.0
        return RetargetResult(
            hand_joint_targets=clipped.astype(np.float32),
            actuated_joint_targets=clipped[GAIA20_ACTUATED_FROM_PHYSICAL].astype(
                np.float32
            ),
            wrist_transform=wrist.copy(),
            residual=float(np.mean(residuals) + clipping_penalty + degeneracy_penalty),
        )
