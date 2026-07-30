from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    def reset(self) -> None: ...

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray: ...


class ZeroPolicy:
    def __init__(self, action_dim: int = 22) -> None:
        self.action_dim = action_dim

    def reset(self) -> None:
        return None

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        del observation
        return np.zeros(self.action_dim, dtype=np.float32)


class SmolVLAPolicyAdapter:
    """Loads a fine-tuned LeRobot SmolVLA checkpoint only when requested."""

    def __init__(
        self,
        model_path: str,
        task: str,
        device: str = "cuda",
        action_dim: int = 22,
    ) -> None:
        try:
            import torch
            from lerobot.policies import make_pre_post_processors
            from lerobot.policies.smolvla import SmolVLAPolicy
        except ImportError as exc:
            raise RuntimeError(
                "Install the training extra on Ubuntu: pip install -e '.[train]'"
            ) from exc
        self.torch = torch
        self.device = torch.device(device)
        self.task = task
        self.action_dim = int(action_dim)
        self.model = SmolVLAPolicy.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.model.config,
            model_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

    def reset(self) -> None:
        self.model.reset()

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        from lerobot.policies.utils import prepare_observation_for_inference

        selected = {
            key: value.copy()
            for key, value in observation.items()
            if key == "observation.state" or key.startswith("observation.images.")
        }
        frame = prepare_observation_for_inference(
            selected,
            device=self.device,
            task=self.task,
            robot_type=None,
        )
        with self.torch.inference_mode():
            processed = self.preprocess(frame)
            action = self.model.select_action(processed)
            action = self.postprocess(action)
        result = action.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if result.shape[0] < self.action_dim:
            raise RuntimeError(f"SmolVLA produced only {result.shape[0]} action dimensions")
        return np.clip(result[: self.action_dim], -1.0, 1.0)
