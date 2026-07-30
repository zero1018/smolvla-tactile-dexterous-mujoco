from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = (
    "observation.images.overhead",
    "observation.images.wrist",
    "observation.state",
    "observation.tactile",
    "action",
    "reward",
    "terminated",
    "truncated",
)


@dataclass
class EpisodeBuffer:
    task: str
    seed: int
    frames: dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {key: [] for key in REQUIRED_KEYS}
    )
    infos: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        observation: dict[str, np.ndarray],
        action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> None:
        for key in REQUIRED_KEYS:
            if key.startswith("observation."):
                value = observation[key]
            elif key == "action":
                value = action
            elif key == "reward":
                value = np.float32(reward)
            elif key == "terminated":
                value = np.bool_(terminated)
            else:
                value = np.bool_(truncated)
            self.frames[key].append(np.asarray(value))
        self.infos.append(info)

    @property
    def length(self) -> int:
        return len(self.frames["action"])

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {key: np.stack(values) for key, values in self.frames.items()}


class NativeDatasetWriter:
    """Simple inspectable format used before optional LeRobot conversion."""

    def __init__(
        self,
        root: str | Path,
        overwrite: bool = False,
        state_dim: int = 31,
        action_dim: int = 22,
    ) -> None:
        self.root = Path(root)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.episodes_dir = self.root / "episodes"
        if self.root.exists() and any(self.root.iterdir()) and not overwrite:
            raise FileExistsError(f"dataset is not empty: {self.root}")
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def write(self, episode: EpisodeBuffer) -> Path:
        if episode.length == 0:
            raise ValueError("cannot write an empty episode")
        index = len(self.records)
        data_path = self.episodes_dir / f"episode_{index:06d}.npz"
        meta_path = self.episodes_dir / f"episode_{index:06d}.json"
        np.savez_compressed(data_path, **episode.as_arrays())
        success = bool(episode.infos[-1].get("success", False))
        metadata = {
            "index": index,
            "task": episode.task,
            "seed": episode.seed,
            "length": episode.length,
            "success": success,
            "final_info": episode.infos[-1],
            "data": data_path.name,
        }
        meta_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.records.append(metadata)
        self._write_manifest()
        return data_path

    def finalize(self, interrupted: bool = False) -> None:
        self._write_manifest(interrupted=interrupted)

    def _write_manifest(self, interrupted: bool = False) -> None:
        manifest = {
            "format": "dexvla-native-v1",
            "status": "interrupted" if interrupted else "complete",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "tactile_dim": 5,
            "camera_keys": [
                "observation.images.overhead",
                "observation.images.wrist",
            ],
            "episodes": self.records,
        }
        (self.root / "dataset.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def validate_native_dataset(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    manifest_path = root / "dataset.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    state_dim = int(manifest.get("state_dim", 31))
    action_dim = int(manifest.get("action_dim", 22))
    errors: list[str] = []
    total_frames = 0
    successes = 0
    for record in manifest.get("episodes", []):
        path = root / "episodes" / record["data"]
        if not path.is_file():
            errors.append(f"missing episode: {path.name}")
            continue
        with np.load(path) as episode:
            missing = [key for key in REQUIRED_KEYS if key not in episode.files]
            if missing:
                errors.append(f"{path.name}: missing {missing}")
                continue
            lengths = {key: len(episode[key]) for key in REQUIRED_KEYS}
            if len(set(lengths.values())) != 1:
                errors.append(f"{path.name}: unaligned lengths {lengths}")
            if episode["observation.state"].shape[1:] != (state_dim,):
                errors.append(f"{path.name}: wrong state shape")
            if episode["action"].shape[1:] != (action_dim,):
                errors.append(f"{path.name}: wrong action shape")
            if episode["observation.tactile"].shape[1:] != (5,):
                errors.append(f"{path.name}: wrong tactile shape")
            for key in ("observation.state", "observation.tactile", "action", "reward"):
                if not np.all(np.isfinite(episode[key])):
                    errors.append(f"{path.name}: non-finite values in {key}")
            if np.any(np.abs(episode["action"]) > 1.0001):
                errors.append(f"{path.name}: action outside [-1, 1]")
            total_frames += lengths["action"]
        successes += int(record.get("success", False))
    return {
        "valid": not errors,
        "format": manifest.get("format"),
        "episodes": len(manifest.get("episodes", [])),
        "frames": total_frames,
        "successes": successes,
        "errors": errors,
    }


def lerobot_features(
    image_size: tuple[int, int],
    use_videos: bool = True,
    state_dim: int = 31,
    action_dim: int = 22,
) -> dict[str, dict]:
    height, width = image_size
    image_dtype = "video" if use_videos else "image"
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": [f"state_{i}" for i in range(state_dim)],
        },
        "observation.tactile": {
            "dtype": "float32",
            "shape": (5,),
            "names": [f"finger_{name}" for name in ("thumb", "index", "middle", "ring", "little")],
        },
        "observation.images.overhead": {
            "dtype": image_dtype,
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist": {
            "dtype": image_dtype,
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": [f"joint_{i}" for i in range(action_dim)],
        },
    }


class LeRobotDatasetWriter:
    def __init__(
        self,
        root: str | Path,
        repo_id: str,
        fps: int,
        image_size: tuple[int, int],
        use_videos: bool = True,
        state_dim: int = 31,
        action_dim: int = 22,
    ) -> None:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise RuntimeError(
                "LeRobot is optional. Use Python 3.12 and install the training extra: "
                "pip install -e '.[train]'"
            ) from exc
        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=Path(root),
            fps=fps,
            robot_type="rm65_gaia20_proxy",
            features=lerobot_features(
                image_size,
                use_videos,
                state_dim=state_dim,
                action_dim=action_dim,
            ),
            use_videos=use_videos,
            image_writer_threads=4,
        )

    def write(self, episode: EpisodeBuffer) -> None:
        arrays = episode.as_arrays()
        for index in range(episode.length):
            frame = {
                key: arrays[key][index]
                for key in (
                    "observation.state",
                    "observation.tactile",
                    "observation.images.overhead",
                    "observation.images.wrist",
                    "action",
                )
            }
            frame["task"] = episode.task
            self.dataset.add_frame(frame)
        self.dataset.save_episode()

    def finalize(self, interrupted: bool = False) -> None:
        del interrupted
        self.dataset.finalize()
