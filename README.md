# ACP 爬楼梯实验（MuJoCo / uv）

**Genesis Stage 1 训练已接入**：使用论文奖励 + PPO，支持 CPU/CUDA 批量物理、checkpoint 恢复和完整动作评估。服务器安装与启动见 [Genesis 训练说明](docs/genesis.md)。readable-mimic 的源码常量和机器人资源仅直接引用，不复制它的 data。

这是 **ACP Stage 1 的独立实验原型**，不是作者官方实现。当前已搭建 G1 楼梯场景、九部位接触数据处理、468 维 Actor / 特权 Critic 和 PPO 训练入口。真实 Mixamo 爬楼梯素材尚未提供，当前测试使用明确标记的原地站立合成数据，不能用它判断爬楼梯训练效果。

## 播放已提供的 G1 CSV 上楼动作

`data/raw/CMU__83__83_35_stageii.csv` 是 30 Hz、262 帧的 G1 运动学轨迹，列为根世界位置 3、根 xyzw 四元数 4、模型顺序的关节角 29。直接播放保留全部关节角，无需重复 retarget。当前场景按该轨迹足部落点配置为三级台阶：级高 0.135 m、踏步深 0.34 m、起始 x=1.36 m。整体轨迹旋转 180° 对齐正 X 方向，原文件保持原样；台阶是根据落脚位置近似匹配，非原始扫描环境。

```powershell
.\scripts\play_stairs.ps1
```

窗口中空格暂停/继续，鼠标调整视角，关闭窗口结束。也可直接运行：

```powershell
uv run acp-stairs play-csv data/raw/CMU__83__83_35_stageii.csv --fps 30 --loop
uv run acp-stairs play-csv data/raw/CMU__83__83_35_stageii.csv --fps 30 --video output/cmu_stairs_playback.mp4
```

这是 `qpos + mj_forward` 的参考轨迹播放，不是 PPO 控制或动力学验证。更改楼梯后旧的 NPZ 数据场景哈希失效，若需训练应重新处理。

## Ubuntu CUDA 服务器安装（uv）

Ubuntu 服务器使用 Bash 和独立 uv 环境，不运行 `.ps1`。在项目根目录执行：

```bash
export READABLE_MIMIC_ROOT=/path/to/readable-mimic
uv python install 3.11
uv sync --project runtimes/genesis --python 3.11 --locked
uv run --project runtimes/genesis python -m acp_stairs.genesis_train prepare \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
uv run --project runtimes/genesis python -m acp_stairs.genesis_train train \
  --device cuda:0 --num-envs 64 --iterations 10 \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
```

直接使用 uv 安装与运行，无需安装脚本或激活虚拟环境；机器人资产直接引用服务器现有路径。当前 CSV 需放在 `data/raw/CMU__83__83_35_stageii.csv`（Git 默认忽略动作文件，上传包内已包含）。短训通过后可改为 `--num-envs 4096 --iterations 5000`。

详细安装、恢复训练与评估见 [Genesis 训练说明](docs/genesis.md)。

## Windows 本机 MuJoCo 安装（可选，Ubuntu 跳过）

在项目根目录运行 PowerShell：

```powershell
.\scripts\setup.ps1
uv run acp-stairs doctor
uv run pytest -q
```

Python 3.11；依赖由 `uv.lock` 锁定。MuJoCo 仿真运行在 CPU，PPO 默认也使用 CPU。`doctor` 的 CUDA 状态表示当前 PyTorch 是否可用 CUDA，不是完整的显卡硬件检测。官方模型保存在 `third_party/mujoco_menagerie`，遵守其 `unitree_g1/LICENSE`。场景生成到 `output/scene.xml`，修改 `configs/scene.yaml` 后重新运行 `uv run acp-stairs scene`，并重新处理动作数据。

## 先验证整条程序链

一键运行：`.\scripts\smoke.ps1`。也可分别执行：

```powershell
uv run acp-stairs fixture
uv run acp-stairs preview data/processed/standing_fixture.npz --video output/standing_reference.mp4
uv run acp-stairs train --motion data/processed/standing_fixture.npz --iterations 3 --num-envs 2 --allow-synthetic
```

控制台打印训练输出目录。用其中实际路径替换下面的 `<run>`：

```powershell
uv run acp-stairs evaluate output/runs/<run>/checkpoint.pt --episodes 1 --video output/evaluation.mp4
```

每次训练保存 `config.json`、`metrics.csv`、`checkpoint.pt`；评估另存 `evaluation.json`。训练成功率对应当前 backward curriculum 的剩余动作，评估始终从完整动作的 0% 开始。合成站立数据只用于 smoke check，训练入口默认拒绝它，必须显式加 `--allow-synthetic`。

## 接入真实爬楼梯动作

1. 在 [Mixamo](https://www.mixamo.com/) 登录并下载爬楼梯 FBX 动作，优先带角色骨架、非 In Place，保留 root displacement。将原始文件放在 `data/raw/`。保存下载名称、帧率和单位以便溯源；这里不附带或再分发 Adobe 动作。
2. 用 Blender 导入 FBX，烘焙骨架动画并导出 BVH。当前 CLI **不直接解析 FBX**。BVH 需要 Hips、Left/RightFoot、Left/RightLeg、Left/RightHand、Left/RightForeArm；支持 `mixamorig:` 前缀。默认输入为 Y-up、厘米。骨骼命名不匹配时会明确报错。
3. 按下面命令运行实验性逐帧位置 IK；`--scale` 控制米制单位，`--yaw` 控制世界朝向，`--offset x y z` 控制场景平移：

```powershell
uv run acp-stairs retarget data/raw/stair_climbing.bvh --scale 0.01 --output data/processed/stairs.npz
uv run acp-stairs preview data/processed/stairs.npz --video output/stairs_reference.mp4
```

4. **先检查参考动作**：脚底是否贴合台阶、根节点是否逐级上升、膝/手是否穿模、关节是否到限位。场景台阶必须与动作的步幅/高度匹配。当前默认 3 级、级高 13.5 cm、踏步深 34 cm、宽 1.2 m；这些是实验选择，不是论文给定值。此 IK 只有位置拟合、关节范围和时间平滑，没有论文中的全身方向目标与障碍距离约束，不能保证环境接触保持或物理可行性。穿模必须先修正，不能直接靠 PPO 弥补。
5. 参考动作通过检查后再训练和评估：

```powershell
uv run acp-stairs train --motion data/processed/stairs.npz --iterations 1000 --num-envs 8
uv run acp-stairs evaluate output/runs/<run>/checkpoint.pt --episodes 1 --video output/stairs_evaluation.mp4
```

也可从外部重定向器导入已对齐的 G1 轨迹：

```powershell
uv run acp-stairs pack data/raw/g1_reference.npz --output data/processed/stairs.npz
```

输入 NPZ 含 `qpos: (T,36)` 和 `fps: scalar`，训练要求 50 Hz。qpos 是当前 MuJoCo 模型顺序，根姿态 quaternion 为 **wxyz**；六个腕关节应为零。不能直接导入其他 G1 版本的关节数组。关节/部位顺序记录在输出 metadata 中。

## 数据协议

输出 NPZ（`allow_pickle=False`）包含：

| 字段 | 形状 | 含义 |
|---|---|---|
| qpos / qvel | T×36 / T×35 | 根状态及完整 G1 关节状态 |
| contact_flags | T×9 | 运动学几何接触标记 |
| contact_positions | T×9×3 | 世界坐标表面接触点，无效为零 |
| body_positions | T×9×3 | 九个身体链接原点，供瞬时跟踪奖励使用 |
| contact_targets / target_valid | T×9×3 / T×9 | 1.5 s 内当前或下一次有效接触点及掩码 |
| terrain_scan | T×63×3 | 以 root yaw 对齐采样的世界坐标地形点 |
| metadata | JSON 字符串 | 来源、synthetic 标记、模型关节顺序、场景哈希、标签方法 |

部位顺序是左右脚、左右膝、左右手、左右肘、骨盆。机器人碰撞几何按最近的这些祖先链接归属，因此膝类别包括小腿、肘包括前臂、骨盆包括其他未被更近类别覆盖的躯干几何。这是当前模型近似，不是解剖学点传感器。

离线参考标签使用 `mj_geomDistance <= 1.5 cm`；它表示几何接近，**不是接触力**。单帧孤立标签会被滤除。在线 reward 使用 `mj_contactForce`，仅考虑机器人和世界的接触，垂直力阈值 1 N，四个物理子步进行 OR。Actor 的接触点转换到当前 root 的 yaw frame，转换后再按掩码清零。地形由真实仿真几何射线生成，不是 LiDAR 神经建图；在线会随实际 root 位置重新扫描。

数据处理同时保存逐帧最小几何距离；穿透超过 3 cm 的参考会被训练入口拒绝，必须先修正动作/场景并重新处理。该阈值是本实验 QA 选择。

## 与论文的一致项和差异

依据 [论文](https://arxiv.org/html/2610.31608v1) 的 Tracker 描述与 Tables S4/S6：

- Actor 468 维：75×5 本体历史 + 63 高度 + 27 接触目标 + 3 目标指令；MLP 512/256/128，ELU，输出 23 个位置偏移；缩放 0.25，50 Hz Actor、200 Hz PD。
- Asymmetric Actor-Critic：Actor 不直接读取参考关节轨迹；本实验 Critic 727 维，包含当前本体状态、187×3 地形点、线速度及参考特权信息。Critic 的 MLP 结构沿用 Actor，是实现选择。
- PPO：rollout 24、5 epochs、8 minibatches、clip 0.2、value coefficient 1、grad norm 1、gamma 0.99、lambda 0.95、初始 lr 1e-4、KL target 0.02、entropy 0.006。KL 调整因子和上下限为实现选择。
- CSI 从 0.9 开始，每累计 20 个完整成功的剩余片段向前移动 0.05；20 个样本窗口是本实验选择。完整动作评估另行报告。
- Table 3 的 Stage-1 主跟踪奖励、接触奖励、动作变化、扭矩、关节软限位和身体加速度项已实现；未实现 torque saturation loss、关节速度上限惩罚、论文的域随机化/观测噪声。PD gains、失败条件、初始策略方差、数据滤波和关节锁定均是本实验选择。
- G1 Menagerie 是 29 自由度模型，本实验用等式约束锁定 6 个腕关节并移除相应 actuator，保留 23 个控制量；不声称与论文机器人动力学完全一致。
- 论文在 Isaac Lab 以每 worker 12,000 环境训练；本实验串行 CPU MuJoCo，默认 4 环境。论文 Stage 1 报告使用 3 张 RTX 4090 约一天。本实验短跑只验证代码与梯度，不能与论文性能比较。

本项目目前只实现 Stage 1 原型；Stage 2 Planner、Stage 3 fine-tuning 和实机部署未实现。真实爬楼梯成功率需要真实参考动作、场景对齐和足够训练后测量，当前不作成功声明。
