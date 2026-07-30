# smolVLA + 触觉 + 灵巧手 MuJoCo 全流程

这是一个可运行、可迁移的仿真优先工程，目标是把桌面已有的
`VLM_Grasp_Interactive` 从“VLM + SAM + GraspNet + UR5e 二指夹爪 demo”
升级为：

- RM65 6-DoF 机械臂 + Gaia Hand 20 右手；
- overhead / wrist 双相机；
- 5 路 MuJoCo 指尖触觉；
- HUG / MANO 多指抓取姿态重定向；
- GraspNet 腕部候选 warm-start；
- 自动 episode 采集与 LeRobot 数据集；
- SmolVLA 微调、闭环推理、评测和真机安全接口。

默认场景已经同步两套厂商公开资产：RM65-B 使用 RealMan 官方 URDF/STL，
Gaia Hand 20 右手使用 Stellarobot 官方 URDF/STL。视觉网格、关节坐标系、
轴、限位和四个 `mimic` 远端关节来自官方资产；碰撞体、驱动增益、阻尼、
摩擦仍是 MuJoCo 近似。RM65 J6 和 Gaia 基座按公开 URDF 坐标系共面、同轴
连接，实物转接板厚度和孔位仍待 CAD/真机标定，不能冒充完成标定的动力学
数字孪生。具体边界见
[docs/EMBODIMENT_RM65_GAIA20.md](docs/EMBODIMENT_RM65_GAIA20.md)。

## 架构

```mermaid
flowchart LR
    RGBD["MuJoCo RGB-D"] --> SELECT["TargetSelector<br/>本地 / VLM"]
    SELECT --> SEG["SAM / Box mask"]
    RGBD --> PC["标定点云"]
    SEG --> PC
    PC --> GN["GraspNet<br/>腕部候选"]
    RGBD --> HUG["HUG<br/>MANO 手型"]
    GN --> RETARGET["机械臂 DLS IK"]
    HUG --> RETARGET
    RETARGET --> EXPERT["自动采集专家"]
    EXPERT --> DATA["Native / LeRobot 数据"]
    DATA --> SVLA["SmolVLA 微调"]
    SVLA --> SAFE["触觉安全层"]
    SAFE --> SIM["MuJoCo 评测"]
    SAFE -. "完成标定后" .-> HW["RM65 + Gaia/其他手"]
```

## 已实现的关键规格

| 项目 | 规格 |
|---|---|
| 物理频率 / 控制频率 | 500 Hz / 20 Hz |
| 动作 | 22 维归一化关节目标：RM65 6 轴 + Gaia 16 主动关节 |
| 状态 | 31 维：26 个物理关节位置 + 5 路触觉 |
| 视觉 | 256×256 RGB overhead + wrist |
| 触觉 | thumb/index/middle/ring/little 五路 touch force |
| 安全 | 非有限动作拦截、动作裁剪、指尖硬限力、仿真失稳终止 |
| 数据 | 可审计 NPZ episode；可选 LeRobot v3 |
| 抓取先验 | 脚本 DLS、桌面 GraspNet adapter、HUG pickle adapter |
| 训练 | 官方 `lerobot-train` + `lerobot/smolvla_base` |

SmolVLA 的状态/动作上限默认都是 32 维，本工程的 31/22 维布局无需修改
模型最大维度。Gaia 的 4 个非拇指末端关节按官方 URDF 等比例从动，不占
动作维度，但保留在状态里。触觉既作为独立数据键保存，也已拼入
`observation.state[-5:]`，保证策略能直接使用。

## 1. macOS 本地烟测

推荐 Python 3.10：

```bash
cd 具身学习代码
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e ".[vision,dev]"

pytest
dexvla smoke --steps 12
dexvla graspnet-check
```

不安装 Torch、LeRobot、HUG 权重也能完成 MuJoCo、RGB-D、触觉、IK、采集和
数据验证。

### 交互式可视化

打开原生 MuJoCo Viewer 并实时播放脚本专家：

```bash
dexvla view
```

在 macOS 上该命令会自动切换到 MuJoCo 随包提供的 `mjpython`，不需要手工改变
启动方式。

显示接触点和接触力，或以 0.5 倍速播放：

```bash
dexvla view --contacts --speed 0.5
```

Viewer 中可用鼠标左键旋转、右键平移、滚轮缩放；关闭窗口即可退出。若只想
检查策略相机画面，可导出 overhead 和 wrist 两张 PNG：

```bash
dexvla snapshot --output previews
```

默认在脚本专家运行 20 个控制步后截图，以获得有意义的 wrist 任务视角；使用
`--steps 0` 可改为初始姿态。

macOS 的 MuJoCo 在缺少 `ARB_clip_control` 时会降低 depth 精度；代码会显式
标记 `depth_reliable=False` 并告警。RGB-D 点云、GraspNet/HUG 结果必须在
Ubuntu/EGL 上重新验证，不能用 macOS depth 作为抓取证据。

## 2. 自动采集

先收小样本：

```bash
dexvla collect \
  --policy expert \
  --format native \
  --episodes 5 \
  --max-steps 240 \
  --output datasets/pilot

dexvla validate datasets/pilot
```

原生格式每个 episode 包含：

```text
observation.images.overhead  [T,H,W,3] uint8
observation.images.wrist     [T,H,W,3] uint8
observation.state            [T,31]    float32
observation.tactile          [T,5]     float32
action                       [T,22]    float32, [-1,1]
reward / terminated / truncated
```

代理手的脚本 expert 是数据链和控制链 baseline，不应当被当成高成功率抓取
算法。正式 50+ episode 数据应接入 GraspNet/HUG 候选、筛掉失败 episode，
并在目标物体位置、质量、摩擦、光照和相机扰动上均匀覆盖。

## 3. 复用桌面 GraspNet

默认自动寻找：

```text
~/Desktop/GraspNet/VLM_Grasp_Interactive/graspnet-baseline
~/Desktop/GraspNet/VLM_Grasp_Interactive/logs/log_rs/checkpoint-rs.tar
```

本工程不会复制它们。原因是本地 GraspNet LICENSE 有研究用途和再分发限制。
Adapter 会：

1. 用 MuJoCo 当前相机姿态实时生成内外参；
2. 从 mask 和米制 depth 反投影点云；
3. 延迟加载并缓存 GraspNet；
4. 输出相机坐标和世界坐标的抓取候选；
5. 把二指抓取候选当作腕部位姿，不假装它包含五指手型。

详细见 [docs/GRASPNET_COMPAT.md](docs/GRASPNET_COMPAT.md)。

## 4. HUG → MANO → 灵巧手

先从当前仿真导出 HUG 官方输入：

```bash
dexvla hug-capture --camera overhead --output runs/hug_capture
```

输出：

- `rgb.png`：8-bit RGB；
- `depth.png`：16-bit 毫米深度；
- `intrinsics.txt`：`fx fy cx cy`。

HUG 当前官方代码只发布推理，依赖 CUDA、MANO 和权重。本仓库锁定审计时的
HUG commit，并且不分发 MANO。运行 `scripts/setup_hug.sh` 查看安装步骤。

`ManoToProxyHandRetargeter` 从 21 个 MANO 关键点先计算 Gaia 官方顺序的
20 个物理关节目标，再输出 16 个主动关节命令；四个非拇指 distal 关节按照
官方 `mimic` 关系跟随。真机仍必须重新标定方向、零偏、指尖非线性和力控。
HUG 输出为 pickle，只有对本机生成且可信的文件才可传
`trusted_pickle=True`，避免任意代码执行。

## 5. Ubuntu / LeRobot / SmolVLA

推荐 Ubuntu 24.04、Python 3.12 和 NVIDIA 驱动。完整安装会配置系统库、
MuJoCo/EGL、测试工具以及锁定的 LeRobot 0.6.0 + SmolVLA：

```bash
git clone https://github.com/zero1018/smolvla-tactile-dexterous-mujoco.git
cd smolvla-tactile-dexterous-mujoco
./scripts/bootstrap_ubuntu.sh --train
source .venv/bin/activate
```

只运行仿真、采集和数据验证，不安装 Torch/LeRobot：

```bash
./scripts/bootstrap_ubuntu.sh --sim-only
```

脚本会运行完整测试、MuJoCo EGL 冒烟测试和环境诊断。详细的系统包、CUDA
检查、无显示器服务器配置以及 HUG 独立环境见
[docs/UBUNTU_MIGRATION.md](docs/UBUNTU_MIGRATION.md)。

生成 LeRobot 数据：

```bash
dexvla collect \
  --format lerobot \
  --episodes 50 \
  --repo-id "$HF_USER/dexvla_visual_tactile_pick" \
  --output datasets/lerobot_pick
```

打印训练命令：

```bash
dexvla train-command \
  --repo-id "$HF_USER/dexvla_visual_tactile_pick" \
  --steps 20000 \
  --batch-size 32
```

或直接：

```bash
./scripts/train_smolvla.sh "$HF_USER/dexvla_visual_tactile_pick"
```

闭环评测：

```bash
dexvla evaluate \
  --policy smolvla \
  --model-path runs/smolvla_visual_tactile/checkpoints/last/pretrained_model \
  --episodes 30 \
  --device cuda \
  --output runs/eval/report.json
```

SmolVLA 文档建议从约 50 个高质量 episode 起步，并让每种物体/位置变化
重复出现。开始长训练前先用 100 steps 验证数据键、CUDA 和显存。

## 6. 真机迁移

`src/dexvla_mujoco/hardware.py` 定义了硬件协议、关节标定和安全 envelope。
默认 `HardwareNotConfigured` 失败关闭，不会发任何真机动作。

真机前至少补齐：

- RM65/Gaia 厂商关节名、限位、单位、方向、零偏；
- 手眼、基座、工具和触觉标定；
- 速度、加速度、单周期增量、工作空间和指尖力限制；
- 通信超时、看门狗、硬急停；
- 低速空载 → 软物体 → 单物体 → 多物体逐级验证。

完整清单见 [docs/UBUNTU_MIGRATION.md](docs/UBUNTU_MIGRATION.md)。

## 目录

```text
src/dexvla_mujoco/
  env.py             MuJoCo/Gymnasium、双相机、触觉
  control.py         DLS IK 和脚本采集专家
  perception.py      相机标定、点云、GraspNet adapter
  targeting.py       本地/VLM selector 和 SAM adapter
  retarget.py        MANO 21 点到 Gaia20 物理/主动关节
  hug_bridge.py      HUG RGB-D 与可信输出桥
  dataset.py         Native/LeRobot writers
  policy.py          Zero/SmolVLA policies
  collector.py       采集与指标
  hardware.py        真机协议和安全边界
assets/
  ASSET_MANIFEST.yaml
configs/
docs/
scripts/
tests/
```

## 许可证和证据边界

- 本项目代码和 procedural proxy：MIT。
- GraspNet：外部、研究用途、不可在本项目再分发。
- HUG code：外部 MIT；模型卡条款另看。
- MANO：需注册，不能随项目分发。
- 桌面工程中缺清晰许可证的 Apple/Banana/table 资产没有复制。

本项目证明的是“工程接口与数据链已跑通”，不证明 Gaia/RM65 真机效果，也不
把代理仿真成功率当成 sim2real 证据。真实论文/报告结论必须用多 seed、
真实成功判据和真机评测重新建立。

独立审计及修复映射见 [docs/AUDIT_RESOLUTION.md](docs/AUDIT_RESOLUTION.md)。
