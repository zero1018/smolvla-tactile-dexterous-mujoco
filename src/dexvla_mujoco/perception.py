from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    t_world_cv: np.ndarray

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        name: str,
        width: int,
        height: int,
    ) -> PinholeCamera:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id < 0:
            raise KeyError(f"camera not found: {name}")
        fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
        fy = 0.5 * height / np.tan(0.5 * fovy)
        fx = fy
        r_world_mj = data.cam_xmat[cam_id].reshape(3, 3)
        # MuJoCo: +x right, +y up, camera looks down -z.
        # OpenCV/GraspNet: +x right, +y down, +z forward.
        r_mj_cv = np.diag([1.0, -1.0, -1.0])
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = r_world_mj @ r_mj_cv
        transform[:3, 3] = data.cam_xpos[cam_id]
        return cls(width, height, fx, fy, width / 2.0, height / 2.0, transform)

    def unproject(
        self,
        depth_m: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.shape != (self.height, self.width):
            raise ValueError(
                f"depth shape {depth.shape} does not match {(self.height, self.width)}"
            )
        valid = np.isfinite(depth) & (depth > 0)
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool)
        v, u = np.nonzero(valid)
        z = depth[v, u]
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        return np.column_stack([x, y, z]).astype(np.float32), np.column_stack([u, v])

    def cv_pose_to_world(self, translation: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        t_cv_grasp = np.eye(4, dtype=np.float64)
        t_cv_grasp[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        t_cv_grasp[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
        return self.t_world_cv @ t_cv_grasp


@dataclass(frozen=True)
class GraspCandidate:
    score: float
    width_m: float
    translation_cv: np.ndarray
    rotation_cv: np.ndarray
    t_world_grasp: np.ndarray


class ExternalGraspNetAdapter:
    """Lazy adapter for the user's desktop graspnet-baseline checkout."""

    def __init__(
        self,
        baseline_root: str | Path,
        checkpoint: str | Path,
        device: str = "cuda:0",
        num_points: int = 10000,
    ) -> None:
        self.baseline_root = Path(baseline_root).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device_name = device
        self.num_points = int(num_points)
        self._net: Any = None

    def _load(self) -> tuple[Any, Any, Any]:
        if not self.baseline_root.is_dir():
            raise FileNotFoundError(f"graspnet-baseline not found: {self.baseline_root}")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"GraspNet checkpoint not found: {self.checkpoint}")
        import sys

        for relative in ("models", "utils"):
            candidate = str(self.baseline_root / relative)
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
        import torch
        from graspnet import GraspNet, pred_decode
        from graspnetAPI import GraspGroup

        if self._net is None:
            device = torch.device(
                self.device_name if torch.cuda.is_available() else "cpu"
            )
            net = GraspNet(
                input_feature_dim=0,
                num_view=300,
                num_angle=12,
                num_depth=4,
                cylinder_radius=0.05,
                hmin=-0.02,
                hmax_list=[0.01, 0.02, 0.03, 0.04],
                is_training=False,
            ).to(device)
            try:
                checkpoint = torch.load(
                    self.checkpoint,
                    map_location=device,
                    weights_only=True,
                )
            except TypeError as exc:
                raise RuntimeError(
                    "Safe GraspNet checkpoint loading requires a PyTorch version "
                    "that supports weights_only=True"
                ) from exc
            net.load_state_dict(checkpoint["model_state_dict"])
            net.eval()
            self._net = (net, pred_decode, GraspGroup, device)
        return self._net

    def predict(
        self,
        depth_m: np.ndarray,
        camera: PinholeCamera,
        mask: np.ndarray,
        max_candidates: int = 32,
        seed: int = 0,
    ) -> list[GraspCandidate]:
        import torch

        points, _ = camera.unproject(depth_m, mask)
        if len(points) == 0:
            return []
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(points), self.num_points, replace=len(points) < self.num_points)
        sampled = points[indices]
        net, pred_decode, grasp_group_type, device = self._load()
        end_points = {
            "point_clouds": torch.from_numpy(sampled[None].astype(np.float32)).to(device)
        }
        with torch.inference_mode():
            decoded = pred_decode(net(end_points))[0].detach().cpu().numpy()
        group = grasp_group_type(decoded)
        group.nms().sort_by_score()
        candidates: list[GraspCandidate] = []
        for grasp in list(group)[:max_candidates]:
            candidates.append(
                GraspCandidate(
                    score=float(grasp.score),
                    width_m=float(grasp.width),
                    translation_cv=np.asarray(grasp.translation, dtype=np.float64),
                    rotation_cv=np.asarray(grasp.rotation_matrix, dtype=np.float64),
                    t_world_grasp=camera.cv_pose_to_world(
                        grasp.translation, grasp.rotation_matrix
                    ),
                )
            )
        return candidates


def desktop_graspnet_defaults() -> tuple[Path, Path]:
    root = Path.home() / "Desktop" / "GraspNet" / "VLM_Grasp_Interactive"
    return root / "graspnet-baseline", root / "logs" / "log_rs" / "checkpoint-rs.tar"
