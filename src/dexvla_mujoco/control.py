from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import mujoco
import numpy as np

from .config import ExpertConfig
from .env import DexVLAMujocoEnv


class Phase(Enum):
    CLEARANCE = auto()
    APPROACH = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    HOLD = auto()


@dataclass
class DampedLeastSquaresIK:
    damping: float = 0.04
    position_gain: float = 2.0
    orientation_gain: float = 1.25
    orientation_weight: float = 0.45
    max_delta_rad: float = 0.04

    @staticmethod
    def orientation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
        current = np.asarray(current, dtype=np.float64).reshape(3, 3)
        target = np.asarray(target, dtype=np.float64).reshape(3, 3)
        return 0.5 * sum(
            (np.cross(current[:, axis], target[:, axis]) for axis in range(3)),
            start=np.zeros(3, dtype=np.float64),
        )

    def solve_pose(
        self,
        env: DexVLAMujocoEnv,
        position_target: np.ndarray,
        rotation_target: np.ndarray,
        current_ctrl: np.ndarray,
    ) -> np.ndarray:
        jacp = np.zeros((3, env.model.nv), dtype=np.float64)
        jacr = np.zeros((3, env.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(env.model, env.data, jacp, jacr, env._palm_site_id)
        cols = env.actuator_dof_adr[: env.arm_dofs]
        position_error = np.asarray(position_target, dtype=np.float64) - env.palm_position
        current_rotation = env.data.site_xmat[env._palm_site_id].reshape(3, 3)
        orientation_error = self.orientation_error(current_rotation, rotation_target)
        jacobian = np.vstack(
            [
                jacp[:, cols],
                self.orientation_weight * jacr[:, cols],
            ]
        )
        error = np.concatenate(
            [
                self.position_gain * position_error,
                self.orientation_weight * self.orientation_gain * orientation_error,
            ]
        )
        regularized = jacobian @ jacobian.T + (self.damping**2) * np.eye(6)
        dq = jacobian.T @ np.linalg.solve(regularized, error)
        dq = np.clip(dq, -self.max_delta_rad, self.max_delta_rad)
        next_ctrl = np.asarray(current_ctrl, dtype=np.float64).copy()
        next_ctrl[: env.arm_dofs] += dq
        next_ctrl[: env.arm_dofs] = np.clip(
            next_ctrl[: env.arm_dofs],
            env.ctrl_low[: env.arm_dofs],
            env.ctrl_high[: env.arm_dofs],
        )
        return next_ctrl


def rotation_matrix_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


class ScriptedGraspExpert:
    """Six-dimensional DLS expert used to bootstrap imitation-learning episodes."""

    def __init__(self, env: DexVLAMujocoEnv, config: ExpertConfig | None = None) -> None:
        self.env = env
        self.config = config or ExpertConfig()
        self.ik = DampedLeastSquaresIK()
        self.phase = Phase.CLEARANCE
        self.phase_steps = 0
        self.ctrl_target = env.data.ctrl.copy()
        self.object_target = env.object_position.copy()
        self.clearance_target = env.palm_position + np.array([0.0, 0.0, 0.18])
        self.reference_rotation = env.data.site_xmat[env._palm_site_id].reshape(3, 3).copy()

    def reset(self) -> None:
        self.phase = Phase.CLEARANCE
        self.phase_steps = 0
        self.ctrl_target = self.env.data.ctrl.copy()
        self.object_target = self.env.object_position.copy()
        self.clearance_target = self.env.palm_position + np.array([0.0, 0.0, 0.18])
        self.reference_rotation = (
            self.env.data.site_xmat[self.env._palm_site_id].reshape(3, 3).copy()
        )

    def _advance(self, phase: Phase) -> None:
        self.phase = phase
        self.phase_steps = 0

    def _hand_target(self, closed: float) -> None:
        hand = self.ctrl_target[self.env.arm_dofs :]
        lows = self.env.ctrl_low[self.env.arm_dofs :]
        highs = self.env.ctrl_high[self.env.arm_dofs :]
        desired = lows + closed * (highs - lows)
        spread_indices = np.array([0, 4, 7, 10, 13])
        desired[spread_indices] = 0.5 * (lows[spread_indices] + highs[spread_indices])
        step = np.clip(desired - hand, -0.045, 0.045)
        self.ctrl_target[self.env.arm_dofs :] = hand + step

    def _wrist_rotation(self, pitch: float) -> np.ndarray:
        yaw = float(np.arctan2(self.object_target[1], self.object_target[0] + 0.08))
        world_yaw = rotation_matrix_xyz(roll=0.0, pitch=0.0, yaw=yaw)
        local_pitch = rotation_matrix_xyz(roll=0.0, pitch=pitch, yaw=0.0)
        return world_yaw @ self.reference_rotation @ local_pitch

    def _solve_pose(self, target: np.ndarray, pitch: float) -> np.ndarray:
        rotation = self._wrist_rotation(pitch)
        self.ctrl_target = self.ik.solve_pose(
            self.env,
            position_target=target,
            rotation_target=rotation,
            current_ctrl=self.ctrl_target,
        )
        return rotation

    def _pose_reached(self, target: np.ndarray, rotation: np.ndarray) -> bool:
        current_rotation = self.env.data.site_xmat[self.env._palm_site_id].reshape(3, 3)
        orientation_error = self.ik.orientation_error(current_rotation, rotation)
        return (
            np.linalg.norm(self.env.palm_position - target)
            < self.config.position_tolerance_m
            and np.linalg.norm(orientation_error) < self.config.orientation_tolerance_rad
        )

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        del observation
        obj = self.object_target
        palm_offset = np.array([-0.105, 0.0, 0.0])
        self.phase_steps += 1

        if self.phase is Phase.CLEARANCE:
            target = self.clearance_target
            rotation = self._solve_pose(target, self.config.clearance_pitch_rad)
            self._hand_target(0.05)
            if self._pose_reached(target, rotation) or self.phase_steps > 55:
                self._advance(Phase.APPROACH)

        elif self.phase is Phase.APPROACH:
            target = obj + palm_offset + np.array([0.0, 0.0, self.config.approach_height_m])
            rotation = self._solve_pose(target, self.config.approach_pitch_rad)
            self._hand_target(0.08)
            if self._pose_reached(target, rotation) or self.phase_steps > 70:
                self._advance(Phase.DESCEND)

        elif self.phase is Phase.DESCEND:
            target = obj + palm_offset + np.array([0.0, 0.0, self.config.grasp_height_m])
            rotation = self._solve_pose(target, self.config.grasp_pitch_rad)
            self._hand_target(0.12)
            if self._pose_reached(target, rotation) or self.phase_steps > 70:
                self._advance(Phase.CLOSE)

        elif self.phase is Phase.CLOSE:
            max_force = float(np.max(self.env.tactile_reading.force_n))
            close = 0.78 if max_force < self.config.max_fingertip_force_n else 0.55
            self._hand_target(close)
            if (
                np.count_nonzero(
                    self.env.tactile_reading.force_n >= self.config.tactile_close_threshold_n
                )
                >= 2
                or self.phase_steps > 55
            ):
                self._advance(Phase.LIFT)

        elif self.phase is Phase.LIFT:
            target = obj + palm_offset + np.array(
                [0.0, 0.0, self.config.grasp_height_m + self.config.lift_height_m]
            )
            self._solve_pose(target, self.config.lift_pitch_rad)
            self._hand_target(0.68)
            if self.phase_steps > 90:
                self._advance(Phase.HOLD)

        else:
            self._hand_target(0.62)

        return self.env.normalize_ctrl(self.ctrl_target)
