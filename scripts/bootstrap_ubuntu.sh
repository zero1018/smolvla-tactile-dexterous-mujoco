#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'usage: %s [--train|--sim-only] [--skip-system-packages]\n' "$0"
}

install_train=true
install_system=true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --train)
      install_train=true
      ;;
    --sim-only)
      install_train=false
      ;;
    --skip-system-packages)
      install_system=false
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$(uname -s)" != "Linux" ]]; then
  printf 'This bootstrap targets Ubuntu Linux. Use pip install -e ".[vision,dev]" elsewhere.\n' >&2
  exit 1
fi

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if [[ "$install_system" == true ]]; then
  sudo apt-get update
  sudo apt-get install -y \
    build-essential \
    cmake \
    ffmpeg \
    git \
    git-lfs \
    libavcodec-dev \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavutil-dev \
    libegl1 \
    libgl1 \
    libglew2.2 \
    libglfw3 \
    libosmesa6 \
    libswresample-dev \
    libswscale-dev \
    patchelf \
    pkg-config \
    python3.12 \
    python3.12-dev \
    python3.12-venv
fi

if ! command -v python3.12 >/dev/null 2>&1; then
  printf 'python3.12 is required. On Ubuntu 24.04 install python3.12 and python3.12-venv.\n' >&2
  exit 1
fi

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel

extras="vision,dev"
if [[ "$install_train" == true ]]; then
  extras="vision,train,dev"
fi
python -m pip install \
  --constraint requirements/constraints-ubuntu.txt \
  --editable ".[$extras]"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
python -m pytest
python -m ruff check src tests
dexvla smoke --steps 12
./scripts/verify_ubuntu.sh

printf '\nInstallation complete. Activate with: source .venv/bin/activate\n'
printf 'For a desktop MuJoCo window, run: MUJOCO_GL=glfw dexvla view\n'
