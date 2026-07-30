# Ubuntu / CUDA 迁移

## 已锁定的目标环境

| 项目 | 版本或要求 |
|---|---|
| 操作系统 | Ubuntu 24.04 x86_64 |
| Python | 3.12 |
| MuJoCo | 3.2.7 |
| LeRobot | 0.6.0 |
| SmolVLA | `lerobot/smolvla_base` |
| NVIDIA | 宿主机驱动可被 `nvidia-smi` 识别 |
| 无显示器渲染 | `MUJOCO_GL=egl` |

LeRobot 0.6 系列已要求 Python 3.12，因此不要继续使用旧的 Python 3.10
训练环境。HUG 的依赖与 LeRobot 不同，仍应使用独立环境。

## 环境 A：MuJoCo + LeRobot + SmolVLA

完整安装：

```bash
git clone https://github.com/zero1018/smolvla-tactile-dexterous-mujoco.git
cd smolvla-tactile-dexterous-mujoco
./scripts/bootstrap_ubuntu.sh --train
source .venv/bin/activate
```

脚本会安装以下 Ubuntu 系统包：

```text
build-essential cmake pkg-config patchelf git git-lfs
python3.12 python3.12-dev python3.12-venv
ffmpeg 以及 libav* 开发库
libegl1 libgl1 libglfw3 libglew2.2 libosmesa6
```

随后依据 `requirements/constraints-ubuntu.txt` 安装项目、视觉依赖、测试工具
和 `lerobot[smolvla,training]==0.6.0`，并自动执行：

```text
pytest
ruff check
dexvla smoke --steps 12
scripts/verify_ubuntu.sh
```

如果系统包已由管理员安装：

```bash
./scripts/bootstrap_ubuntu.sh --train --skip-system-packages
```

只需要 MuJoCo 仿真、自动采集和原生 NPZ 数据时：

```bash
./scripts/bootstrap_ubuntu.sh --sim-only
```

### EGL 与桌面 Viewer

服务器或 SSH 环境：

```bash
export MUJOCO_GL=egl
dexvla smoke --steps 12
```

有图形桌面的工作站：

```bash
MUJOCO_GL=glfw dexvla view
```

`nvidia-smi` 不可用时，MuJoCo CPU 仿真仍可运行，但 SmolVLA CUDA 训练不可用。
先修复宿主机 NVIDIA 驱动，不要在 Python 环境里安装或覆盖内核驱动。

### 数据与训练

采集 LeRobot 数据：

```bash
dexvla collect \
  --format lerobot \
  --episodes 50 \
  --max-steps 240 \
  --repo-id "$HF_USER/dexvla_visual_tactile_pick" \
  --output datasets/lerobot_pick
```

训练前先登录 Hugging Face：

```bash
hf auth login
```

先做 100 步预检：

```bash
./scripts/train_smolvla.sh \
  "$HF_USER/dexvla_visual_tactile_pick" \
  runs/smolvla_preflight \
  100
```

确认数据键、CUDA、显存和 checkpoint 输出正常后，再执行 20k steps：

```bash
./scripts/train_smolvla.sh "$HF_USER/dexvla_visual_tactile_pick"
```

## 环境 B：HUG

```bash
./scripts/setup_hug.sh
```

HUG、MANO、PyTorch Geometric 与 LeRobot 的版本组合不同，必须保留为独立
Conda 环境。MANO 需要自行注册下载，不能随项目分发。将 MANO 文件放入
`third_party/hug/assets/mano_models/`，然后按锁定 HUG commit 的 README
完成 CUDA 包安装。

导出 HUG 输入：

```bash
source .venv/bin/activate
dexvla hug-capture --camera overhead --output runs/hug_capture
```

HUG 推理后，只加载自己生成且可信的 pickle：

```python
result = load_hug_prediction(path, camera, trusted_pickle=True)
```

## 迁移到真实硬件前

必须补齐：

1. 厂商 SDK、关节限位、零位、方向与单位；
2. RM65 工具坐标、手眼标定和工作空间；
3. 实物转接板 CAD/厚度与 J6—Gaia 安装零位；
4. Gaia Hand 指尖非线性与触觉标定；
5. 网络超时、看门狗、速度/力/单步增量限制；
6. 独立硬急停；
7. 低速空载、软物体、单物体逐级测试。

`HardwareNotConfigured` 默认失败关闭，防止仿真命令误发真机。

## 上游依据

- [LeRobot 安装文档](https://huggingface.co/docs/lerobot/installation)
- [LeRobot SmolVLA 文档](https://huggingface.co/docs/lerobot/smolvla)
- [MuJoCo Python 文档](https://mujoco.readthedocs.io/en/stable/python.html)
