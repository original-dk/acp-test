# Genesis ACP Stage 1

本实现选择 **论文奖励 + PPO**，使用 Genesis 作为并行物理后端。没有把完整参考关节轨迹暴露给 Actor；也没有将 readable-mimic 原来的 full-motion Actor 直接称为 ACP。`readable-mimic` 仅被只读引用：其 G1 源码常量提供 PD、armature、限矩、速度限制和默认姿态，模型与网格直接使用它的 `data/g1_description`，不复制该项目的 `data`。

## 已实现的训练接口

- 23 个策略动作（两腿 12 + 腰 3 + 两臂 8），关节目标 `q_default + 0.25*a`。六个腕关节由 PD 保持零位；它们仍在 29-DoF 物理模型中。
- 50 Hz 策略、200 Hz 物理/PD，GPU/CPU 均使用批量张量环境。
- Actor 468 维：5×75 本体历史、9×7 局部高度、九部位接触目标、3 维 goal。
- 特权 Critic 727 维，包含参考运动学、九部位位置/标记，以及 17×11×3 地形扫描；Actor 不包含这些参考运动学。
- PPO 采用论文 Table S6 Stage 1 的 24 steps、5 epochs、8 minibatches、clip .2、value coefficient 1、grad norm 1、gamma .99、lambda .95、初始 lr 1e-4、KL target .02、entropy .006；MLP 512/256/128 ELU。
- Table 3 的 Stage 1 项：根位置/姿态、根速度、关节位置/速度、接触标签、base/world 身体位置、两阶动作变化、扭矩、扭矩饱和、关节软限位、关节速度限位和身体加速度。`metrics.csv` 保存各项均值；总奖励为 `.02*sum(weighted_terms)`。
- CSI 初始 phase .9，每 20 个成功剩余片段达到 .99 成功比例后前移 .05。20 个样本窗口、失败阈值、PD 参数、策略初始标准差是本实现选择。
- 接触目标在 root yaw frame 内编码，无效部位在坐标转换后清零。在线接触标签用 Genesis 各链接净接触力的世界垂直分量，1 N 阈值并汇总四个子步；自碰撞关闭。
- checkpoint 保存 Actor、Critic、优化器、更新数、交互步数、CSI phase、随机数状态和数据来源。恢复时重新初始化进行中的 episode，不保证逐步位级重现。

## Ubuntu 服务器：uv 安装与 CUDA 短训

所有命令在本项目根目录执行；Ubuntu 不使用 `setup.ps1` 或现有 Windows 虚拟环境。先确认服务器已安装 uv、NVIDIA 驱动，以及可读取的 readable-mimic 源码和机器人资源：

```bash
uv --version
nvidia-smi
export READABLE_MIMIC_ROOT=/path/to/readable-mimic
uv python install 3.11
uv sync --project runtimes/genesis --python 3.11 --locked
```

直接使用 uv 安装和检查 CUDA，无需运行安装脚本：

```bash
uv python install 3.11
uv sync --project runtimes/genesis --python 3.11 --locked
uv run --project runtimes/genesis python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

安装环境在 `runtimes/genesis/.venv`，后续使用 `uv run --project runtimes/genesis ...`，不用手动激活。Git 不包含动作 CSV，服务器另放入 `data/raw/CMU__83__83_35_stageii.csv`，或使用已包含该 CSV 的上传包。readable-mimic 的数据仍直接引用、不复制。

## Windows 本机 CPU 验证（可选，Ubuntu 跳过）

直接复用已存在的 Genesis Python，不修改它的包或数据：

```powershell
.\scripts\train_genesis.ps1 -Device cpu -NumEnvs 4 -Iterations 100
```

也可显式运行，所有命令均从 acp-test 根目录执行：

```powershell
$env:PYTHONPATH = "$PWD/src"
$pythonGenesis = "D:/pycharm_project/readable-mimic/.venv-genesis/Scripts/python.exe"
& $pythonGenesis -m acp_stairs.genesis_train prepare
& $pythonGenesis -u -m acp_stairs.genesis_train train --device cpu --num-envs 4 --iterations 100
```

配置在 `configs/genesis_stage1.yaml`。`prepare` 将已提供的 30 Hz G1 CSV 重采样到 50 Hz：根平移和关节角插值、四元数 SLERP；旋转 180° 对齐楼梯，仅用一个常量高度偏移将第一帧足底对齐地面。保存参考到 `data/processed/genesis_stairs.npz`，详细检查在 `output/genesis_reference_report.json`。这不是重新 retarget，也没有逐帧修脚或编造参考动作。

默认输入是 `data/raw/CMU__83__83_35_stageii.csv`；`--motion` 可换成其他相同格式的 CSV，但必须同时匹配场景几何。离线几何标签由 MuJoCo 计算，真实训练物理、在线接触力来自 Genesis。高度扫描直接查询同一组台阶的精确解析表面，是本实验的理想地形观测，不是 LiDAR 建图。

## Linux CUDA 服务器

生成可上传源码包（仅包含本项目和当前单条 CSV，不含外部 data、环境缓存或其他动作数据）：

```powershell
python scripts/package_server.py
```

输出 `output/acp-stairs-genesis-server.tar.gz`，服务器解压后进入 `acp-stairs`。可用 `--checkpoint output/genesis_runs/<run>/checkpoint.pt` 一并携带训练状态。服务器仍需提供 readable-mimic 源码及其 G1 模型/网格的现有路径。

上传本项目源码、`configs`、`runtimes/genesis`（含锁文件）和当前 CSV。服务器需要已有 readable-mimic 源码及其机器人文件，可直接指定已有路径；不需要迁移它的其他动作数据。

```bash
cd /path/to/acp-test
export READABLE_MIMIC_ROOT=/path/to/readable-mimic
uv run --project runtimes/genesis python -m acp_stairs.genesis_train prepare \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
uv run --project runtimes/genesis python -m acp_stairs.genesis_train train \
  --device cuda:0 --num-envs 4096 --iterations 5000 \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
```

独立 uv 环境位于 `runtimes/genesis/.venv`，不影响现有 MuJoCo 环境。版本锁定 Genesis 1.4.5、PyTorch 2.9.0、MuJoCo 3.11.0、Pillow 11.3.0；Linux 从 PyTorch cu128 索引安装。需要支持 CUDA 12.8 wheel 的 NVIDIA 驱动和足够显存。脚本先检查 `torch.cuda.is_available()`，显式要求 CUDA 时不会静默退回 CPU。

初次建议先 `--num-envs 64 --iterations 10` 验证服务器环境，再增加并行数；论文 Stage 1 是每 worker 12,000 环境，本实现可用 `--num-envs 12000`，是否容纳应由实际显存决定。目前是单 GPU/单进程，不包含论文的多 worker 分布式更新。

GPU 数学与 PPO 单元测试（会分别执行 CPU 和 CUDA 两组）：

```bash
uv run --project runtimes/genesis --with pytest pytest -q tests/test_genesis_math.py
```

安装后准备数据和训练：

```bash
uv sync --project runtimes/genesis --locked
uv run --project runtimes/genesis python -m acp_stairs.genesis_train prepare \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
uv run --project runtimes/genesis python -u -m acp_stairs.genesis_train train \
  --device cuda:0 --num-envs 4096 --iterations 5000 \
  --readable-mimic-root "$READABLE_MIMIC_ROOT"
```

恢复训练（`iterations` 表示最终目标更新数，不是额外更新数）：

```bash
uv run --project runtimes/genesis python -m acp_stairs.genesis_train train \
  --device cuda:0 --num-envs 4096 --iterations 5000 \
  --readable-mimic-root "$READABLE_MIMIC_ROOT" \
  --resume output/genesis_runs/<run>/checkpoint.pt
```

换服务器后重新 prepare，再指定新模型路径。恢复检查动作和模型 SHA256、关节索引、台阶配置和对齐高度，绝对路径可以变化。

## 完整动作评估

训练末段成功不等于上楼成功。评估始终从动作第 0 帧开始，使用确定性 Actor 和真实 Genesis 动力学：

```bash
uv run --project runtimes/genesis python -m acp_stairs.genesis_train evaluate \
  --device cuda:0 --readable-mimic-root "$READABLE_MIMIC_ROOT" \
  --checkpoint output/genesis_runs/<run>/checkpoint.pt \
  --video output/genesis_stairs_evaluation.mp4
```

视频渲染也由 Genesis 完成。服务器若未配置可用的离屏图形驱动，可先不带 `--video` 做数值评估。报告保存在 checkpoint 同目录的 `evaluation.json`，包含完整轨迹成功标记、结束帧和 base error。

视频编码复用 readable-mimic 的 `GenesisVideoWriter`（进程内 PyAV），避免 Windows 上 Genesis 渲染后继承 ffmpeg 子进程句柄失败。

## 实验差异与验证范围

这是独立的 Stage 1 实验实现。Genesis 替代 Isaac Lab；PD 和 armature 沿用 readable-mimic；手腕采用 PD 固定目标；地形是对齐动作的三级规则楼梯；接触部位由最近指定祖先链接归属，膝/肘类别含其下级肢段。扭矩饱和项用显式 PD 估计未限幅力矩，与 Genesis 隐式 PD 内部值不完全相同。域随机化与观测噪声尚未实现，`noise: true` 会被拒绝。Stage 2/3 未实现。

CPU 物理测试不能证明 CUDA 内核或训练吞吐已验证。本机没有可用 CUDA PyTorch，GPU 参数化测试会明确 skip；服务器首次运行须验证 CUDA 物理与 PPO 短训后再长训。训练日志与完整动作评估才是学习效果证据，不将入口可运行等同于已学会上楼。

实现依据：[ACP 论文](https://arxiv.org/html/2610.31608v1) 的 Stage 1、Table 3、Tables S4/S6；[Genesis 1.4.5 RigidEntity API](https://genesis-world.readthedocs.io/en/v1.4.5/api_reference/engine/entity/rigid_entity/rigid_entity.html)；本地 readable-mimic 的 `sim_genesis.py`、G1 常量和 `render_genesis.py`。
