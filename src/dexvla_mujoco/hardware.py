from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class RobotHardware(Protocol):
    action_dim: int

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def read_joint_positions(self) -> np.ndarray: ...

    def read_tactile_force_n(self) -> np.ndarray: ...

    def send_joint_targets(self, target: np.ndarray) -> None: ...

    def emergency_stop(self) -> None: ...


@dataclass(frozen=True)
class JointCalibration:
    sim_low: np.ndarray
    sim_high: np.ndarray
    hardware_low: np.ndarray
    hardware_high: np.ndarray
    direction: np.ndarray
    offset: np.ndarray

    def __post_init__(self) -> None:
        sizes = {
            np.asarray(value).shape
            for value in (
                self.sim_low,
                self.sim_high,
                self.hardware_low,
                self.hardware_high,
                self.direction,
                self.offset,
            )
        }
        if len(sizes) != 1:
            raise ValueError(f"calibration arrays must have the same shape: {sizes}")

    def sim_to_hardware(self, sim_joint_target: np.ndarray) -> np.ndarray:
        target = np.asarray(sim_joint_target, dtype=np.float64)
        alpha = (target - self.sim_low) / np.maximum(self.sim_high - self.sim_low, 1e-8)
        mapped = self.hardware_low + alpha * (self.hardware_high - self.hardware_low)
        mapped = self.direction * mapped + self.offset
        return np.clip(mapped, self.hardware_low, self.hardware_high)


@dataclass(frozen=True)
class SafetyEnvelope:
    joint_low: np.ndarray
    joint_high: np.ndarray
    max_delta_per_cycle: np.ndarray
    tactile_hard_limit_n: float

    def filter(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        tactile_force_n: np.ndarray,
    ) -> np.ndarray:
        proposed = np.asarray(proposed, dtype=np.float64)
        current = np.asarray(current, dtype=np.float64)
        tactile = np.asarray(tactile_force_n, dtype=np.float64)
        if not np.all(np.isfinite(proposed)):
            raise ValueError("non-finite hardware action")
        if np.any(tactile >= self.tactile_hard_limit_n):
            raise RuntimeError("tactile hard limit reached; caller must stop motion")
        bounded_delta = np.clip(
            proposed - current,
            -self.max_delta_per_cycle,
            self.max_delta_per_cycle,
        )
        return np.clip(current + bounded_delta, self.joint_low, self.joint_high)


class HardwareNotConfigured:
    """Fail-closed placeholder until vendor SDKs and calibration are supplied."""

    action_dim = 22

    def connect(self) -> None:
        raise RuntimeError(
            "Real hardware is intentionally disabled. Configure RM65/Gaia SDK "
            "adapters, calibration, watchdog, workspace bounds, and emergency stop first."
        )

    def disconnect(self) -> None:
        return None

    def emergency_stop(self) -> None:
        return None
