from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EnvConfig:
    scene: str = "rm65_b_gaia20_right.xml"
    control_hz: int = 20
    physics_hz: int = 500
    image_size: tuple[int, int] = (256, 256)
    max_episode_steps: int = 240
    task: str = "pick up the red object with the dexterous hand"
    object_position: tuple[float, float, float] = (0.49, 0.0, 0.375)
    object_xy_jitter: tuple[float, float] = (0.055, 0.08)
    tactile_force_limit_n: float = 12.0
    seed: int = 42

    @property
    def frame_skip(self) -> int:
        if self.physics_hz % self.control_hz:
            raise ValueError("physics_hz must be an integer multiple of control_hz")
        return self.physics_hz // self.control_hz


@dataclass(frozen=True)
class ExpertConfig:
    approach_height_m: float = 0.13
    grasp_height_m: float = 0.055
    lift_height_m: float = 0.18
    position_tolerance_m: float = 0.025
    orientation_tolerance_rad: float = 0.12
    clearance_pitch_rad: float = 0.0
    approach_pitch_rad: float = -0.25
    grasp_pitch_rad: float = -0.45
    lift_pitch_rad: float = -0.15
    tactile_close_threshold_n: float = 0.35
    max_fingertip_force_n: float = 8.0


@dataclass(frozen=True)
class DomainRandomizationConfig:
    enabled: bool = True
    object_mass_range_kg: tuple[float, float] = (0.06, 0.22)
    friction_range: tuple[float, float] = (0.7, 1.4)
    light_position_jitter_m: float = 0.15
    camera_position_jitter_m: float = 0.01


@dataclass(frozen=True)
class PipelineConfig:
    environment: EnvConfig = field(default_factory=EnvConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )
    collector: dict[str, Any] = field(default_factory=dict)


def _tuple_fields(raw: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    cooked = dict(raw)
    for name in names:
        if name in cooked:
            cooked[name] = tuple(cooked[name])
    return cooked


def load_config(path: str | Path | None = None) -> PipelineConfig:
    if path is None:
        path = Path(__file__).parent / "configs" / "default.yaml"
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    env = EnvConfig(
        **_tuple_fields(
            raw.get("environment", {}),
            ("image_size", "object_position", "object_xy_jitter"),
        )
    )
    expert = ExpertConfig(**raw.get("expert", {}))
    dr = DomainRandomizationConfig(
        **_tuple_fields(
            raw.get("domain_randomization", {}),
            ("object_mass_range_kg", "friction_range"),
        )
    )
    return PipelineConfig(
        environment=env,
        expert=expert,
        domain_randomization=dr,
        collector=raw.get("collector", {}),
    )
