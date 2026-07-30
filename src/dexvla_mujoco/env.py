from __future__ import annotations

import platform
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from .config import DomainRandomizationConfig, EnvConfig
from .tactile import TactileProcessor, TactileReading, TactileSafetyFilter


class DexVLAMujocoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: EnvConfig | None = None,
        domain_randomization: DomainRandomizationConfig | None = None,
        render_mode: str = "rgb_array",
    ) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.domain_randomization = domain_randomization or DomainRandomizationConfig()
        self.render_mode = render_mode
        scene_path = Path(__file__).parent / "assets" / "mjcf" / self.config.scene
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 1.0 / self.config.physics_hz

        self.actuator_joint_ids = self.model.actuator_trnid[:, 0].copy()
        self.actuator_qpos_adr = self.model.jnt_qposadr[self.actuator_joint_ids].copy()
        self.actuator_dof_adr = self.model.jnt_dofadr[self.actuator_joint_ids].copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self.action_dim = int(self.model.nu)
        actuator_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) or ""
            for index in range(self.model.nu)
        ]
        self.arm_dofs = sum(name.startswith("arm_") for name in actuator_names)
        if self.arm_dofs != 6:
            raise ValueError(f"RM65 scene must expose 6 arm actuators, found {self.arm_dofs}")
        state_joint_ids = [
            joint_id
            for joint_id in range(self.model.njnt)
            if (
                (name := mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
                ))
                and (name.startswith("arm_j") or name.startswith("right_"))
            )
        ]
        self.state_qpos_adr = self.model.jnt_qposadr[state_joint_ids].copy()
        self.state_dim = len(self.state_qpos_adr) + 5
        finger_names = ("thumb", "index", "middle", "ring", "little")
        self.finger_flex_action_indices = tuple(
            tuple(
                index
                for index, name in enumerate(actuator_names)
                if name.startswith(f"{finger}_a") and not name.endswith("_a1")
            )
            for finger in finger_names
        )

        self._object_joint_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")
        self._object_qpos_adr = int(self.model.jnt_qposadr[self._object_joint_id])
        self._object_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "target_object")
        self._object_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self._palm_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "palm_site")
        self._initial_object_z = float(self.config.object_position[2])
        self._base_object_mass = float(self.model.body_mass[self._object_body_id])
        self._base_object_friction = self.model.geom_friction[self._object_geom_id].copy()

        height, width = self.config.image_size
        image_space = gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                "observation.images.overhead": image_space,
                "observation.images.wrist": image_space,
                "observation.state": gym.spaces.Box(
                    -np.inf, np.inf, (self.state_dim,), np.float32
                ),
                "observation.tactile": gym.spaces.Box(0.0, 1.0, (5,), np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.action_dim,), np.float32)

        self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._depth_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._depth_renderer.enable_depth_rendering()
        self.depth_reliable = platform.system() != "Darwin"
        if not self.depth_reliable:
            warnings.warn(
                "MuJoCo depth accuracy may be degraded on macOS without ARB_clip_control; "
                "verify GraspNet/HUG point clouds on Ubuntu with EGL.",
                UserWarning,
                stacklevel=2,
            )
        self._tactile = TactileProcessor(self.config.tactile_force_limit_n)
        self._safety = TactileSafetyFilter(
            self.arm_dofs,
            finger_flex_indices=self.finger_flex_action_indices,
        )
        self._reading = self._tactile.update(np.zeros(5, dtype=np.float32))
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        self._step_count = 0
        self._invalid_action_count = 0
        self._safety_interventions = 0
        self._max_contacts = 0
        self._failure_reason: str | None = None

    def _id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx < 0:
            raise KeyError(f"MuJoCo object not found: {name}")
        return idx

    @property
    def task(self) -> str:
        return self.config.task

    @property
    def tactile_reading(self) -> TactileReading:
        return self._reading

    @property
    def palm_position(self) -> np.ndarray:
        return self.data.site_xpos[self._palm_site_id].copy()

    @property
    def object_position(self) -> np.ndarray:
        return self.data.xpos[self._object_body_id].copy()

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return self.ctrl_low + 0.5 * (action + 1.0) * (self.ctrl_high - self.ctrl_low)

    def normalize_ctrl(self, ctrl: np.ndarray) -> np.ndarray:
        ctrl = np.asarray(ctrl, dtype=np.float32)
        span = np.maximum(self.ctrl_high - self.ctrl_low, 1e-6)
        return np.clip(2.0 * (ctrl - self.ctrl_low) / span - 1.0, -1.0, 1.0)

    def _set_initial_pose(self) -> None:
        arm_q = np.array([1.5708, -1.229, 1.562, 0.0, 0.50, 0.0])
        hand_q = np.zeros(16, dtype=np.float64)
        spread_indices = {0, 4, 7, 10, 13}
        hand_q[[index for index in range(16) if index not in spread_indices]] = 0.08
        actuator_q = np.concatenate([arm_q, hand_q])
        if np.any(actuator_q < self.ctrl_low) or np.any(actuator_q > self.ctrl_high):
            raise ValueError("initial joint pose is outside actuator control ranges")
        self.data.qpos[self.actuator_qpos_adr] = actuator_q
        for finger in ("index", "middle", "ring", "little"):
            source_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, f"right_{finger}_joint_3")
            passive_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, f"right_{finger}_joint_4")
            self.data.qpos[self.model.jnt_qposadr[passive_id]] = self.data.qpos[
                self.model.jnt_qposadr[source_id]
            ]
        self.data.ctrl[:] = actuator_q

    def _randomize(self, rng: np.random.Generator) -> None:
        self.model.body_mass[self._object_body_id] = self._base_object_mass
        self.model.geom_friction[self._object_geom_id] = self._base_object_friction
        base = np.asarray(self.config.object_position, dtype=np.float64)
        jitter = np.asarray(self.config.object_xy_jitter, dtype=np.float64)
        xy = base[:2] + rng.uniform(-jitter, jitter)
        qadr = self._object_qpos_adr
        self.data.qpos[qadr : qadr + 3] = [xy[0], xy[1], base[2]]
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        if self.domain_randomization.enabled:
            mass = rng.uniform(*self.domain_randomization.object_mass_range_kg)
            friction = rng.uniform(*self.domain_randomization.friction_range)
            self.model.body_mass[self._object_body_id] = mass
            self.model.geom_friction[self._object_geom_id, 0] = friction
        else:
            self.model.body_mass[self._object_body_id] = self._base_object_mass
            self.model.geom_friction[self._object_geom_id] = self._base_object_friction

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._set_initial_pose()
        self._randomize(self.np_random)
        if options and "object_position" in options:
            qadr = self._object_qpos_adr
            self.data.qpos[qadr : qadr + 3] = np.asarray(options["object_position"], dtype=float)
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = self.data.qpos[self.actuator_qpos_adr]
        self._tactile.reset()
        self._safety.reset()
        self._reading = self._tactile.update(np.zeros(5, dtype=np.float32))
        self._last_action = self.normalize_ctrl(self.data.ctrl)
        self._step_count = 0
        self._invalid_action_count = 0
        self._safety_interventions = 0
        self._max_contacts = 0
        self._failure_reason = None
        return self._observation(), self._info()

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.action_dim,):
            raise ValueError(f"expected action shape {(self.action_dim,)}, got {action.shape}")
        if not np.all(np.isfinite(action)):
            self._invalid_action_count += 1
            action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        action = np.clip(action, -1.0, 1.0)
        safe_action, intervened = self._safety(action, self._last_action, self._reading)
        self._safety_interventions += int(intervened)
        self.data.ctrl[:] = self.denormalize_action(safe_action)
        unstable = False
        for _ in range(self.config.frame_skip):
            mujoco.mj_step(self.model, self.data)
            unstable = (
                not np.all(np.isfinite(self.data.qpos))
                or not np.all(np.isfinite(self.data.qvel))
                or not np.all(np.isfinite(self.data.qacc))
                or float(np.max(np.abs(self.data.qvel))) > 100.0
                or float(np.max(np.abs(self.data.qacc))) > 1e6
            )
            if unstable:
                self._failure_reason = "unstable_simulation"
                break
        self._reading = self._tactile.update(self.data.sensordata[:5])
        self._max_contacts = max(
            self._max_contacts, int(np.count_nonzero(self._reading.in_contact))
        )
        self._last_action = safe_action
        self._step_count += 1

        lift = float(self.object_position[2] - self._initial_object_z)
        reach = float(np.linalg.norm(self.palm_position - self.object_position))
        contact_count = int(np.count_nonzero(self._reading.in_contact))
        reward = -reach + 0.08 * contact_count + 5.0 * max(lift, 0.0)
        success = self._is_success(lift)
        unstable |= float(self.object_position[2]) > 2.0
        if unstable:
            self._failure_reason = "unstable_simulation"
            reward -= 10.0
        terminated = success
        truncated = unstable or self._step_count >= self.config.max_episode_steps
        return self._observation(), reward, terminated, truncated, self._info()

    def _state(self) -> np.ndarray:
        qpos = self.data.qpos[self.state_qpos_adr].astype(np.float32)
        return np.concatenate([qpos, self._reading.normalized]).astype(np.float32)

    def _render_camera(self, name: str) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=name)
        return self._renderer.render().copy()

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "observation.images.overhead": self._render_camera("overhead"),
            "observation.images.wrist": self._render_camera("wrist"),
            "observation.state": self._state(),
            "observation.tactile": self._reading.normalized.copy(),
        }

    def _info(self) -> dict[str, Any]:
        lift = float(self.object_position[2] - self._initial_object_z)
        grasp_held = self._grasp_held()
        success = lift >= 0.08 and grasp_held
        return {
            "task": self.task,
            "step": self._step_count,
            "object_position": self.object_position.astype(float).tolist(),
            "palm_position": self.palm_position.astype(float).tolist(),
            "tactile_force_n": self._reading.force_n.astype(float).tolist(),
            "contact_count": int(np.count_nonzero(self._reading.in_contact)),
            "height_gain_m": lift,
            "success": success,
            "grasp_held": grasp_held,
            "max_contact_count": self._max_contacts,
            "failure_reason": self._failure_reason,
            "invalid_action_count": self._invalid_action_count,
            "safety_interventions": self._safety_interventions,
            "depth_reliable": self.depth_reliable,
        }

    def _grasp_held(self) -> bool:
        current_contacts = int(np.count_nonzero(self._reading.in_contact))
        palm_distance = float(np.linalg.norm(self.palm_position - self.object_position))
        return current_contacts >= 2 and palm_distance < 0.18

    def _is_success(self, lift: float) -> bool:
        return lift >= 0.08 and self._grasp_held()

    def render(self) -> np.ndarray:
        return self._render_camera("overhead")

    def render_rgbd(self, camera: str = "overhead") -> tuple[np.ndarray, np.ndarray]:
        rgb = self._render_camera(camera)
        self._depth_renderer.update_scene(self.data, camera=camera)
        depth_m = self._depth_renderer.render().copy().astype(np.float32)
        return rgb, depth_m

    def close(self) -> None:
        self._renderer.close()
        self._depth_renderer.close()
