from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset import EpisodeBuffer
from .env import DexVLAMujocoEnv
from .policy import Policy


@dataclass(frozen=True)
class RolloutMetrics:
    seed: int
    frames: int
    success: bool
    total_reward: float
    max_tactile_force_n: float
    safety_interventions: int
    invalid_action_count: int
    height_gain_m: float
    failure_reason: str | None


def rollout(
    env: DexVLAMujocoEnv,
    policy: Policy,
    seed: int,
    max_steps: int | None = None,
    record: bool = True,
) -> tuple[EpisodeBuffer | None, RolloutMetrics]:
    observation, info = env.reset(seed=seed)
    policy.reset()
    episode = EpisodeBuffer(task=env.task, seed=seed) if record else None
    total_reward = 0.0
    max_force = 0.0
    limit = max_steps or env.config.max_episode_steps
    for _ in range(limit):
        action = policy.act(observation)
        next_observation, reward, terminated, truncated, info = env.step(action)
        if episode is not None:
            episode.add(
                observation,
                action,
                reward,
                terminated,
                truncated,
                info,
            )
        total_reward += reward
        max_force = max(max_force, max(info["tactile_force_n"], default=0.0))
        observation = next_observation
        if terminated or truncated:
            break
    return episode, RolloutMetrics(
        seed=seed,
        frames=info["step"],
        success=bool(info["success"]),
        total_reward=float(total_reward),
        max_tactile_force_n=float(max_force),
        safety_interventions=int(info["safety_interventions"]),
        invalid_action_count=int(info["invalid_action_count"]),
        height_gain_m=float(info["height_gain_m"]),
        failure_reason=info.get("failure_reason"),
    )


def aggregate_metrics(metrics: list[RolloutMetrics]) -> dict[str, Any]:
    if not metrics:
        raise ValueError("metrics cannot be empty")
    return {
        "episodes": len(metrics),
        "success_rate": float(np.mean([m.success for m in metrics])),
        "mean_reward": float(np.mean([m.total_reward for m in metrics])),
        "mean_frames": float(np.mean([m.frames for m in metrics])),
        "max_tactile_force_n": float(max(m.max_tactile_force_n for m in metrics)),
        "safety_interventions": int(sum(m.safety_interventions for m in metrics)),
        "invalid_action_count": int(sum(m.invalid_action_count for m in metrics)),
        "mean_height_gain_m": float(np.mean([m.height_gain_m for m in metrics])),
        "per_episode": [m.__dict__ for m in metrics],
    }
