from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TactileReading:
    force_n: np.ndarray
    normalized: np.ndarray
    in_contact: np.ndarray
    over_limit: bool
    force_limit_n: float


class TactileProcessor:
    def __init__(
        self,
        force_limit_n: float,
        contact_threshold_n: float = 0.05,
        smoothing: float = 0.35,
    ) -> None:
        if force_limit_n <= 0:
            raise ValueError("force_limit_n must be positive")
        self.force_limit_n = float(force_limit_n)
        self.contact_threshold_n = float(contact_threshold_n)
        self.smoothing = float(smoothing)
        self._filtered = np.zeros(5, dtype=np.float32)

    def reset(self) -> None:
        self._filtered.fill(0)

    def update(self, raw_force_n: np.ndarray) -> TactileReading:
        raw = np.asarray(raw_force_n, dtype=np.float32).reshape(5)
        raw = np.nan_to_num(raw, nan=0.0, posinf=self.force_limit_n, neginf=0.0)
        raw = np.maximum(raw, 0.0)
        self._filtered = self.smoothing * raw + (1.0 - self.smoothing) * self._filtered
        normalized = np.clip(self._filtered / self.force_limit_n, 0.0, 1.0)
        return TactileReading(
            force_n=self._filtered.copy(),
            normalized=normalized.astype(np.float32),
            in_contact=self._filtered >= self.contact_threshold_n,
            over_limit=bool(np.any(self._filtered >= self.force_limit_n)),
            force_limit_n=self.force_limit_n,
        )


class TactileSafetyFilter:
    """Latched per-finger force limiter with hysteresis."""

    def __init__(
        self,
        arm_dofs: int = 6,
        release_scale: float = 0.08,
        release_threshold_ratio: float = 0.5,
        finger_flex_indices: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        self.arm_dofs = arm_dofs
        self.release_scale = float(release_scale)
        self.release_threshold_ratio = float(release_threshold_ratio)
        self.finger_flex_indices = finger_flex_indices or (
            (arm_dofs + 1, arm_dofs + 2, arm_dofs + 3),
            (arm_dofs + 5, arm_dofs + 6),
            (arm_dofs + 8, arm_dofs + 9),
            (arm_dofs + 11, arm_dofs + 12),
            (arm_dofs + 14, arm_dofs + 15),
        )
        if len(self.finger_flex_indices) != 5:
            raise ValueError("finger_flex_indices must contain five finger groups")
        self._latched = np.zeros(5, dtype=bool)

    def reset(self) -> None:
        self._latched.fill(False)

    def __call__(
        self,
        proposed_action: np.ndarray,
        previous_action: np.ndarray,
        reading: TactileReading,
    ) -> tuple[np.ndarray, bool]:
        proposed = np.asarray(proposed_action, dtype=np.float32).copy()
        previous = np.asarray(previous_action, dtype=np.float32)
        limit = reading.force_limit_n
        self._latched |= reading.force_n >= limit
        self._latched &= reading.force_n >= self.release_threshold_ratio * limit
        if not np.any(self._latched):
            return proposed, False
        intervened = False
        for finger_index, latched in enumerate(self._latched):
            if not latched:
                continue
            flex_indices = np.asarray(
                self.finger_flex_indices[finger_index], dtype=np.int64
            )
            closing = proposed[flex_indices] > previous[flex_indices]
            if not np.any(closing):
                continue
            ratio = max(1.0, float(reading.force_n[finger_index] / limit))
            release = self.release_scale * ratio
            proposed[flex_indices[closing]] = np.maximum(
                -1.0,
                previous[flex_indices[closing]] - release,
            )
            intervened = True
        return proposed, intervened
