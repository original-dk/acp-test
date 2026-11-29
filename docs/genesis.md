# Genesis ACP Stage 1

本实现选择 **论文奖励 + RSL-RL 6.0.0 PPO**，使用 Genesis 作为并行物理后端。没有把完整参考关节轨迹暴露给 Actor；也没有将 readable-mimic 原来的 full-motion Actor 直接称为 ACP。`readable-mimic` 仅被只读引用：其 G1 源码常量提供 PD、armature、限矩、速度限制和默认姿态，模型与网格直接使用它的 `data/g1_description`，不复制该项目的 `data`。

## 已实现的训练接口

- 23 个策略动作（两腿 12 + 腰 3 + 两臂 8），原始动作先限制到 ±10，再将 `q_default + 0.25*a` 投影到模型关节范围。奖励和动作历史使用实际施加的偏移，RSL 概率计算保留原始样本。六个腕关节由 PD 保持零位；它们仍在 29-DoF 物理模型中。
- 50 Hz 策略、200 Hz 物理/PD，GPU/CPU 均使用批量张量环境。
- Actor 468 维：5×75 本体历史、9×7 局部高度、九部位接触目标、3 维 goal。
- 特权 Critic 353 维，包含参考运动学、九部位位置/标记，以及 17×11 高度扫描；Actor 不包含这些参考运动学。
- PPO 采用论文 Table S6 Stage 1 的 24 steps、5 epochs、8 minibatches、clip .2、value coefficient 1、grad norm 1、gamma .99、lambda .95、初始 lr 1e-4、KL target .02、entropy .006；MLP 512/256/128 ELU。
- Table 3 的 Stage 1 项：根位置/姿态、根速度、关节位置/速度、接触标签、base/world 身体位置、两阶动作变化、扭矩、扭矩饱和、关节软限位、关节速度限位和身体加速度。`metrics.csv` 保存各项均值；总奖励为 `.02*sum(weighted_terms)`。
- CSI 初始 phase .9。每个环境独立维护初始化 phase；回合未失败且执行进度达到 .99 后减 .05，否则加 .05，限制在 [0,.99]。这里 .99 是轨迹进度，不是群体成功率。失败环境会退回容易阶段，其他环境不被统一切换。
- 接触目标在 root yaw frame 内编码，无效部位在坐标转换后清零。在线接触标签用 Genesis 各链接净接触力的世界垂直分量，1 N 阈值并汇总四个子步；自碰撞关闭。
- checkpoint 保存 Actor、Critic、优化器、更新数、交互步数、CSI phase、随机数状态和数据来源。恢复时重新初始化进行中的 episode，不保证逐步位级重现。

## 奖励与课程诊断

当前日志中 `reward_*` 都是包含控制步长 0.02 的每步加权贡献，其和等于 `mean_reward`；`tracking_reward + penalty_reward` 同样等于总奖励。旧版日志的分项未乘 0.02，不能与新日志分项直接比较，奖励公式和权重没有因此改变。

PPO 的网络、采样、GAE、rollout storage、minibatch 更新、梯度裁剪和 KL 自适应学习率统一使用 RSL-RL 6.0.0 原生实现：`schedule="adaptive"`，`desired_kl=0.02`。每轮只调用一次原生 `PPO.update()`。不再计算或控制额外的整批 KL，不增加 .04 阈值、回滚、重试、学习率上下限或连续拒绝停止逻辑。

保留更新前的动作均值/存储概率重算一致性检查、策略 std、回报范围等数据诊断。RSL-RL 6.0.0 的原生 update 返回值不包含 KL 统计，因此本项目不再额外计算 `kl`、`post_update_kl_*`、`max_attempted_kl`，也移除相关重试字段。`learning_rate` 是 RSL 原生调度完成后的学习率，可能在一次 update 的不同 minibatch 间变化。

终止日志包含位置、旋转、高度和数值异常失败比例（原因可能重叠）、episode 长度、当前阶段有效 episode 数、课程覆盖率和课程成功率。`remaining_clip_success` 统计本轮结束 episode 的完成比例；没有结束样本时为空。phase 为各环境均值，另记录 min/max 和 20 桶分布，不能把均值变化解读成全体切换。

已修复两个问题：旧课程只查看结束批次最后 20 个环境，可能在一次 rollout 内连续跳过多个阶段；reset 将上一动作设为零，与实际参考姿态控制目标不一致。现在上一动作按实际目标位置反算，动作变化惩罚和本体历史保持一致。

针对采样期动作爆炸，另增加动作/关节目标边界、有限观测边界、物理异常检查与动作幅度诊断。对 BeyondMimic 的逐项核对和尚未迁入的差异见 [核对记录](beyondmimic_comparison.md)。

checkpoint 使用 RSL-RL 原生 actor/critic/optimizer 状态，外加课程、随机数和数据来源信息，标记 training_semantics_version=4。仅支持新训练的 checkpoint；旧自写 PPO 模型不做兼容或转换，请从头训练。

## Ubuntu 安装

在项目根目录执行：

```bash
uv sync
source .venv/bin/activate
```

依赖和 CUDA PyTorch 源均在根目录 `pyproject.toml` 中配置；Linux 使用 PyTorch 2.9.0 cu128。`uv sync` 会安装 Python 环境及依赖，无需安装脚本，也不用设置额外的项目目录。需要服务器已有可用 NVIDIA 驱动。

## 配置路径

默认目录结构：

```text
parent/
  acp-test/
  readable-mimic/
    src/readable_mimic/
    data/g1_description/
```

如果 readable-mimic 放在其他位置，在 `configs/genesis_stage1.yaml` 中修改：

```yaml
readable_mimic_root: /实际路径/readable-mimic
asset_path: /实际路径/readable-mimic/data/g1_description/g1_29dof.xml
```

直接引用它的源码常量和模型，不复制其 data。当前动作 CSV 放在 `data/raw/CMU__83__83_35_stageii.csv`；Git 不包含 CSV，上传包已包含该动作。

## 准备数据与训练

激活环境后执行：

```bash
python prepare.py
python train.py
```

默认使用 CUDA、4096 个环境、5000 次更新，均可直接修改配置文件，无需传设备参数。显式要求的 CUDA 不可用时会报错，不会静默改用 CPU。

首次验证可缩小规模：

```bash
python train.py --num-envs 64 --iterations 10
```

`prepare` 将 30 Hz CSV 重采样到 50 Hz，四元数使用 SLERP；轨迹旋转 180 度，并用单一高度偏移对齐第一帧足底。参考保存到 `data/processed/genesis_stairs.npz`，数据检查报告保存在 `output/genesis_reference_report.json`。离线接触为 MuJoCo 几何距离标签，在线物理和接触力来自 Genesis。Actor 的高度扫描是对应楼梯几何的理想表面观测。

## 恢复与评估

恢复训练（iterations 表示最终目标更新数）：

```bash
python train.py --resume output/genesis_runs/<run>/checkpoint.pt
```

评估从完整动作第 0 帧开始：

```bash
python evaluate.py \
  --checkpoint output/genesis_runs/<run>/checkpoint.pt \
  --video output/genesis_stairs_evaluation.mp4
```

无需视频时省略 `--video`。视频由 Genesis 渲染，并复用 readable-mimic 的进程内 PyAV 编码器。评估报告保存在 checkpoint 同目录的 `evaluation.json`。

测试：

```bash
pytest -q tests/test_genesis_math.py
```

有可用 CUDA 时同时运行 CPU 和 GPU 两组测试。论文 Stage 1 每 worker 使用 12000 环境；本实现为单 GPU/单进程，未包含多 worker 分布式更新。

生成服务器包：

```bash
python scripts/package_server.py
```

包中包含本项目与当前单条 CSV，不含外部 data 或虚拟环境。可加 `--checkpoint output/genesis_runs/<run>/checkpoint.pt` 携带训练状态。换服务器后重新 prepare，恢复会检查动作、模型、台阶和对齐信息，绝对路径可以变化。

## 实验差异与验证范围

这是独立的 Stage 1 实验实现。Genesis 替代 Isaac Lab；PD 和 armature 沿用 readable-mimic；手腕采用 PD 固定目标；地形是对齐动作的三级规则楼梯；接触部位由最近指定祖先链接归属，膝/肘类别含其下级肢段。扭矩饱和项用显式 PD 估计未限幅力矩，与 Genesis 隐式 PD 内部值不完全相同。域随机化与观测噪声尚未实现，`noise: true` 会被拒绝。Stage 2/3 未实现。

CPU 物理测试不能证明 CUDA 内核或训练吞吐已验证。本机没有可用 CUDA PyTorch，GPU 参数化测试会明确 skip；服务器首次运行须验证 CUDA 物理与 PPO 短训后再长训。训练日志与完整动作评估才是学习效果证据，不将入口可运行等同于已学会上楼。

实现依据：[ACP 论文](https://arxiv.org/html/2610.31608v1) 的 Stage 1、Table 3、Tables S4/S6；[Genesis 1.4.5 RigidEntity API](https://genesis-world.readthedocs.io/en/v1.4.5/api_reference/engine/entity/rigid_entity/rigid_entity.html)；本地 readable-mimic 的 `sim_genesis.py`、G1 常量和 `render_genesis.py`。

## 排查日志

可用 `python prepare.py --foot-contact-tolerance 0.02 --reference data/processed/genesis_stairs_foot20mm.npz`
生成独立的脚部接触标签实验参考。该参数以米为单位，只改变左右脚的离线几何标签及由其计算的接触目标。
训练、诊断和评估均传入同一个 `--reference` 路径。默认参考仍用 0.015 m。
续训时可用 `--curriculum-phase-step 0.025` 测试更密的 CSI 初始化点。
该实验从 checkpoint 的各环境 phase 继续推进，论文复现的默认步长仍为 0.05。
可用 `--base-position-weight 6` 单独测试较强的根位置跟踪奖励，论文默认权重为 3。

本楼梯实验中，从原配置第 1850 轮 checkpoint 开始，使用步长 0.025 续训到第 2325 轮，
再用步长 0.0125 续训到第 2750 轮，之后保持步长 0.0125 并将根位置权重提高到 6。
使用原始参考数据的第 4575 轮 checkpoint，从第 0 帧开始达到轨迹完成阈值 64/64 次，
但脚没有登上末级台面。标准评估的 `success` 还要求两只脚均位于末级台面并测到接触。
可用 `--landing-weight 4` 在有参考末级支撑的帧上训练足部世界坐标跟踪。
启用 `--require-top-tread` 后，只有轨迹完成且双脚在末级台面接触的回合才能推进 CSI。
续训可用 `--restart-curriculum-phase 0.75` 将所有环境的起点移到已验证可登顶的参考区间，
继续使用 checkpoint 中的策略和优化器状态。
本次在第 4575 轮开启末级奖励，从第 4875 轮 checkpoint 以
`--curriculum-phase-step 0.025 --base-position-weight 6 --landing-weight 4 --require-top-tread --restart-curriculum-phase 0.75`
续训。第 5350 轮通过从第 0 帧开始的末级落脚验收，确定性和带探索噪声的首回合
完成率分别为 64/64 和 63/64。标准评估平均根位置误差为 0.094 m。
这些参数用于本楼梯复现实验，默认训练仍使用论文的奖励和课程步长。

每 50 轮及 CSI 新最低阶段输出摘要，CSV 每轮保存。`step_diagnostics.jsonl` 每个控制步记录观测组幅度、动作采样/均值、std、奖励、位置误差、重置校验误差，以及按初始化帧分组的完成数、失败原因与终止进度。

原始动作超过 10 或相邻轮奖励下降超过 .08 时保存 `anomaly_XXXXXX_原因.pt`，每类原因最多三个、同类间隔至少25轮；异常退出额外保存。包含策略/优化器/RNG、最近96步的选定样本及当轮异常环境的采样序列。它是诊断现场，不保证精确恢复物理引擎内部状态，不改变 PPO 更新。

每到新的最低初始化阶段保存 `curriculum_XXXXXX.pt`。请保留完整运行目录，包括 manifest、metrics、逐步日志、anomaly 和 checkpoint。

冻结策略对照：

```bash
python diagnose.py --checkpoint output/genesis_runs/旧运行/checkpoint.pt --phases 0.85 0.80
```

分别测试确定性策略、带探索噪声策略和参考关节 PD 基线。该入口允许读取旧727维Critic进行排查。参考 PD 不是动力学可行性的证明。

旧版本保存的完整批次仍可用当前原生 RSL PPO 重放：

```bash
python replay_update.py --bundle output/genesis_runs/旧运行/ppo_rejection_first.pt
```

新训练不再生成 PPO 拒绝文件，因为自定义拒绝与回滚机制已移除。旧文件中的 KL 仅作为历史记录显示，不参与当前重放控制。跨设备浮点结果和随机排列不保证一致。
