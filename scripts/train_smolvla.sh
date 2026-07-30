#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 HF_USER/DATASET_REPO_ID [OUTPUT_DIR] [STEPS]" >&2
  exit 2
fi

dataset_repo_id="$1"
output_dir="${2:-runs/smolvla_visual_tactile}"
steps="${3:-20000}"

python - <<'PY'
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit("SmolVLA training requires the project Python 3.12 environment")

import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; check the NVIDIA driver and PyTorch installation")
print(f"training_device={torch.cuda.get_device_name(0)}")
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
PY

lerobot-train \
  --dataset.repo_id="$dataset_repo_id" \
  --policy.path=lerobot/smolvla_base \
  --output_dir="$output_dir" \
  --steps="$steps" \
  --batch_size=32 \
  --policy.device=cuda \
  --wandb.enable=false
