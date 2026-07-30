# RM65 + Gaia Hand 20 仿真本体说明

## 默认模型

默认 MJCF 是：

```text
src/dexvla_mujoco/assets/mjcf/rm65_b_gaia20_right.xml
```

它组合了两套厂商公开资产：

| 部件 | 上游 | 固定版本 | 许可证 |
|---|---|---|---|
| RealMan RM65-B | `RealManRobot/rm_models` | `bdb12ca3db532cb677ae33fa94795ac9c1b01f98` | Apache-2.0 |
| Gaia Hand 20 right | `StellaRobot-Inc/hand_description` | `5a1266b36fe03f26c95986c5d6efac5a9c7ca0e8` | MIT |

仓库内保留了上游许可证和 `SOURCE.yaml`。RM65 与 Gaia 的视觉 STL、关节
原点、转轴和限位来自上游 URDF。

## 自由度和策略张量

RM65 是 6 轴机械臂。J4、J5、J6 构成腕部姿态链，脚本专家使用完整
`6×N` 位姿 Jacobian，同时最小化位置和方向误差，因此腕部不是固定连接。

Gaia Hand 20 的官方 URDF 有 20 个物理关节。四个非拇指末端关节带有
`mimic` 标签：

```text
index_joint_4  = index_joint_3
middle_joint_4 = middle_joint_3
ring_joint_4   = ring_joint_3
little_joint_4 = little_joint_3
```

因此策略动作与观测分开设计：

```text
action[22] = RM65 J1..J6 + Gaia 16 个主动关节
state[31]  = RM65 6 + Gaia 20 个物理关节 + 5 路指尖触觉
```

Gaia 主动关节顺序为：

```text
thumb:  joint_1, joint_2, joint_3, joint_4
index:  joint_1, joint_2, joint_3
middle: joint_1, joint_2, joint_3
ring:   joint_1, joint_2, joint_3
little: joint_1, joint_2, joint_3
```

HUG/MANO 重定向仍返回 20 个物理目标，便于诊断；下发策略或硬件前使用
`actuated_joint_targets` 的 16 维向量。

## 哪些部分仍是近似

这不是无需标定即可上真机的动力学数字孪生。当前近似包括：

- RM65 与 Gaia 的碰撞体使用稳定的 capsule/box，而不是把高面数 STL
  直接作为接触几何；
- 位置执行器增益、阻尼、armature、摩擦和接触参数是仿真初值；
- RM65 J6 输出坐标系与 Gaia 基座坐标系当前按公开 URDF 共面、同轴直连；
  实物转接板的厚度、孔位和零位仍需拿到 CAD 或真机后标定；
- MuJoCo `touch` 传感器是五路指尖合力代理，不等同于 Gaia 分层触觉协议；
- 真机零偏、方向、关节软限位、速度/加速度和通信 watchdog 尚未标定。

在 Ubuntu 上后训练前，建议先保留当前 22/31 张量布局；拿到真机 SDK 与
标定数据后，只替换 `hardware.py` 映射和上述动力学参数，避免重新训练时再
改变策略维度。如果 Gaia SDK 不直接上报四个被动关节，则按官方 1:1 mimic
关系从对应主动 distal 关节重建这四个状态值。

## 验证

以下测试锁定本体拓扑：

- RM65 恰好 6 个主动关节；
- J4–J6 对末端方向 Jacobian 都有非零贡献；
- Gaia 恰好 20 个物理关节、16 个主动关节和 4 个 mimic 约束；
- 动作是 22 维，状态是 31 维；
- 机器人底座下表面与桌面齐平。

运行：

```bash
pytest -q
dexvla smoke --steps 12
dexvla snapshot --steps 80 --output previews/official_motion
```
