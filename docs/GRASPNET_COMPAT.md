# 与桌面 GraspNet 工程的兼容关系

参考工程：

`~/Desktop/GraspNet/VLM_Grasp_Interactive`

其原始链路是固定相机 RGB-D、Qwen-VL 选框、SAM 分割、GraspNet
二指抓取、硬编码相机外参、UR5e 轨迹和 Robotiq 夹爪。新工程保留了
`TargetSelector → Segmenter → PointCloud → GraspBackend` 边界，但做了以下修正：

| 原工程 | 本工程 |
|---|---|
| 相机位姿在 Python 中手写 | 运行时读取 `cam_xpos/cam_xmat/cam_fovy` |
| 模型在循环内反复加载 | Adapter 首次使用时加载并缓存 |
| bbox/mask/grasp 为空会崩 | 严格验证并给出明确异常 |
| Open3D 默认阻塞 | 核心路径无 GUI |
| 二指 7 维动作 | RM65 6 轴 + Gaia 16 主动关节 = 22 维动作 |
| 无传感器 | 五指 touch sensor + 硬限力 |
| 无数据集 | 原生 episode + LeRobot v3 writer |
| 无闭环评估 | 逐 episode JSON 指标 |

检查本地 backend：

```bash
dexvla graspnet-check
```

在 Python 中：

```python
from dexvla_mujoco.perception import (
    ExternalGraspNetAdapter,
    PinholeCamera,
    desktop_graspnet_defaults,
)

baseline, checkpoint = desktop_graspnet_defaults()
adapter = ExternalGraspNetAdapter(baseline, checkpoint)
camera = PinholeCamera.from_mujoco(model, data, "overhead", 256, 256)
candidates = adapter.predict(depth_m, camera, target_mask)
```

GraspNet 的抓取候选用于腕部 warm-start；它不产生 20 维手型。手型由
HUG/MANO 重定向或脚本专家提供。由于本地 GraspNet 许可证限制，本仓库
只保留接口，不复制其代码、权重或资产。
