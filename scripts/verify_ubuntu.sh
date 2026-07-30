#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import importlib
import platform
import sys

required = ("gymnasium", "mujoco", "numpy", "yaml", "scipy")
print(f"platform={platform.platform()}")
print(f"python={platform.python_version()}")
if sys.version_info[:2] != (3, 12):
    raise SystemExit("Ubuntu training environment requires Python 3.12")
for module_name in required:
    module = importlib.import_module(module_name)
    version = getattr(module, "__version__", "unknown")
    print(f"{module_name}={version}")

try:
    import torch
except ImportError:
    print("torch=not-installed (simulation-only environment)")
else:
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"cuda_runtime={torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")

try:
    import lerobot
except ImportError:
    print("lerobot=not-installed (simulation-only environment)")
else:
    from importlib.metadata import version

    print(f"lerobot={version('lerobot')}")
PY

ffmpeg -version | sed -n '1p'

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  printf 'nvidia-smi=not-found (CUDA training will be unavailable)\n'
fi
