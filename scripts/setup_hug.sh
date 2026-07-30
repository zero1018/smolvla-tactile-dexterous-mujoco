#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
hug_dir="$project_dir/third_party/hug"
hug_commit="10434adc52bee9551b7f9a2598293c4568e6e59c"

if [[ ! -d "$hug_dir/.git" ]]; then
  mkdir -p "$project_dir/third_party"
  git clone https://github.com/kevinywu/hug.git "$hug_dir"
fi

git -C "$hug_dir" fetch origin "$hug_commit"
git -C "$hug_dir" checkout "$hug_commit"

echo "Create the official HUG conda environment:"
echo "  conda env create -f '$hug_dir/environment.yaml'"
echo "Then follow the pinned README for CUDA 12.8 torch packages."
echo "MANO requires registration: https://mano.is.tue.mpg.de/"
echo "Weights:"
echo "  hf download kevinywu/hug hug_full.safetensors --local-dir '$hug_dir/checkpoints/'"
