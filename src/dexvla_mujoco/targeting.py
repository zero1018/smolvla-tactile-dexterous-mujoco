from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TargetSelection:
    name: str
    bbox_xyxy: tuple[int, int, int, int]
    rationale: str = ""

    def clipped(self, width: int, height: int) -> TargetSelection:
        x1, y1, x2, y2 = self.bbox_xyxy
        x1 = int(np.clip(x1, 0, width - 1))
        x2 = int(np.clip(x2, x1 + 1, width))
        y1 = int(np.clip(y1, 0, height - 1))
        y2 = int(np.clip(y2, y1 + 1, height))
        return TargetSelection(self.name, (x1, y1, x2, y2), self.rationale)


class TargetSelector(Protocol):
    def select(self, rgb: np.ndarray, instruction: str) -> TargetSelection: ...


class ColorTargetSelector:
    """Offline selector for the red procedural object in the smoke scene."""

    def select(self, rgb: np.ndarray, instruction: str) -> TargetSelection:
        del instruction
        image = np.asarray(rgb)
        mask = (image[..., 0] > 100) & (image[..., 0] > 1.5 * image[..., 1])
        y, x = np.nonzero(mask)
        if len(x) == 0:
            raise RuntimeError("red target is not visible")
        return TargetSelection(
            "red object",
            (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)),
            "offline color selector",
        )


class OpenAICompatibleVLMSelector:
    """Optional Qwen/OpenAI-compatible selector with strict bbox validation."""

    def __init__(
        self,
        base_url: str,
        model: str = "qwen-vl-plus",
        api_key_env: str = "VLM_API_KEY",
        timeout_s: float = 45.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    def select(self, rgb: np.ndarray, instruction: str) -> TargetSelection:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install the vision extra for VLM JPEG encoding") from exc
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key environment variable: {self.api_key_env}")
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("failed to encode RGB image")
        image_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        prompt = (
            "Select the object requested by the instruction. Return only strict JSON "
            '{"name":"object","bbox":[x1,y1,x2,y2],"rationale":"short"}. '
            f"Instruction: {instruction}"
        )
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("VLM response did not contain a JSON object")
        parsed = json.loads(match.group(0))
        bbox = parsed.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(not isinstance(value, (int, float)) for value in bbox)
        ):
            raise ValueError(f"invalid VLM bbox: {bbox!r}")
        result = TargetSelection(
            str(parsed.get("name", "target")),
            tuple(int(round(value)) for value in bbox),
            str(parsed.get("rationale", "")),
        )
        return result.clipped(rgb.shape[1], rgb.shape[0])


class BoxMaskSegmenter:
    def segment(self, rgb: np.ndarray, target: TargetSelection) -> np.ndarray:
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        x1, y1, x2, y2 = target.clipped(rgb.shape[1], rgb.shape[0]).bbox_xyxy
        mask[y1:y2, x1:x2] = True
        return mask


class ExternalSAMSegmenter:
    def __init__(self, weights: str | Path) -> None:
        self.weights = Path(weights)
        self._predictor = None

    def segment(self, rgb: np.ndarray, target: TargetSelection) -> np.ndarray:
        if not self.weights.is_file():
            raise FileNotFoundError(f"SAM weights not found: {self.weights}")
        if self._predictor is None:
            try:
                from ultralytics.models.sam import Predictor
            except ImportError as exc:
                raise RuntimeError("Install ultralytics to use the SAM adapter") from exc
            self._predictor = Predictor(
                overrides={
                    "task": "segment",
                    "mode": "predict",
                    "model": str(self.weights),
                    "conf": 0.25,
                    "save": False,
                }
            )
        self._predictor.set_image(rgb)
        results = self._predictor(bboxes=[list(target.bbox_xyxy)])
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            raise RuntimeError("SAM returned no mask")
        mask = results[0].masks.data[0].detach().cpu().numpy() > 0
        if mask.shape != rgb.shape[:2]:
            try:
                import cv2
            except ImportError as exc:
                raise RuntimeError("Install OpenCV to resize the SAM mask") from exc
            mask = cv2.resize(
                mask.astype(np.uint8),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if not np.any(mask):
            raise RuntimeError("SAM returned an empty mask")
        return mask
