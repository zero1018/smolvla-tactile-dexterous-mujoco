from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .perception import PinholeCamera
from .retarget import ManoToProxyHandRetargeter, RetargetResult


@dataclass(frozen=True)
class HUGCapture:
    directory: Path
    rgb_path: Path
    depth_path: Path
    intrinsics_path: Path


def write_hug_capture(
    directory: str | Path,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    camera: PinholeCamera,
) -> HUGCapture:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install the vision extra: pip install -e '.[vision]'") from exc
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rgb_path = directory / "rgb.png"
    depth_path = directory / "depth.png"
    intrinsics_path = directory / "intrinsics.txt"
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    depth_mm = np.clip(
        np.rint(np.nan_to_num(depth_m, nan=0.0, posinf=0.0) * 1000.0),
        0,
        np.iinfo(np.uint16).max,
    ).astype(np.uint16)
    if not cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {rgb_path}")
    if not cv2.imwrite(str(depth_path), depth_mm):
        raise OSError(f"failed to write {depth_path}")
    intrinsics_path.write_text(
        f"{camera.fx:.9f} {camera.fy:.9f} {camera.cx:.9f} {camera.cy:.9f}\n",
        encoding="utf-8",
    )
    return HUGCapture(directory, rgb_path, depth_path, intrinsics_path)


def load_hug_prediction(
    path: str | Path,
    camera: PinholeCamera,
    *,
    trusted_pickle: bool = False,
) -> RetargetResult:
    path = Path(path)
    if not trusted_pickle:
        raise ValueError(
            "HUG outputs are pickle files and can execute code while loading; "
            "pass trusted_pickle=True only for a locally generated trusted file"
        )
    with path.open("rb") as handle:
        payload = pickle.load(handle)  # noqa: S301 - explicit trust gate above
    grasp = payload.get("grasp", payload)
    landmarks = np.asarray(grasp["landmarks_3d"], dtype=np.float64)
    t_camera_wrist = np.asarray(grasp["T_camera_wrist"], dtype=np.float64)
    t_world_wrist = camera.t_world_cv @ t_camera_wrist
    return ManoToProxyHandRetargeter().retarget(landmarks, t_world_wrist)


def hug_install_manifest() -> dict[str, str]:
    return {
        "repository": "https://github.com/kevinywu/hug.git",
        "commit": "10434adc52bee9551b7f9a2598293c4568e6e59c",
        "weights": "hf://kevinywu/hug/hug_full.safetensors",
        "license": "MIT (code); MANO has separate registration/license terms",
        "tested_environment": "Ubuntu 22.04/24.04, Python 3.10, CUDA 12.8",
    }


def write_hug_install_manifest(path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(hug_install_manifest(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
