from __future__ import annotations

import shlex
from pathlib import Path

import yaml


def smolvla_train_command(
    dataset_repo_id: str,
    output_dir: str = "runs/smolvla",
    model_path: str = "lerobot/smolvla_base",
    steps: int = 20000,
    batch_size: int = 32,
    device: str = "cuda",
    wandb: bool = False,
) -> list[str]:
    return [
        "lerobot-train",
        f"--dataset.repo_id={dataset_repo_id}",
        f"--policy.path={model_path}",
        f"--output_dir={output_dir}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--policy.device={device}",
        f"--wandb.enable={'true' if wandb else 'false'}",
    ]


def format_command(argv: list[str]) -> str:
    return shlex.join(argv)


def command_from_yaml(path: str | Path, output_dir: str = "runs/smolvla") -> str:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return format_command(
        smolvla_train_command(
            dataset_repo_id=raw["dataset"]["repo_id"],
            output_dir=output_dir,
            model_path=raw["model"]["path"],
            steps=int(raw["training"]["steps"]),
            batch_size=int(raw["training"]["batch_size"]),
            device=raw["model"]["device"],
        )
    )
