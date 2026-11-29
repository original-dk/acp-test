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

PPO 的网络、采样、GAE、rollout storage、minibatch 更新和梯度裁剪由 RSL-RL 6.0.0 实现。学习率只由外层一个 KL 控制器管理，RSL 内部使用 fixed schedule，避免内部 1e-5 下限与外部更低学习率冲突。整批平均 KL 超过默认 .04 时恢复网络与 Adam，再使用相同 batch 和随机排列，将学习率减半重试，最多重试 8 次；不删除尾部样本，不放宽 KL 阈值。成功后保存更新，失败则恢复，连续 10 轮没有有效更新时保存现场并终止，避免空跑数千轮。正常首尝试 KL < target/2 时下轮学习率乘 1.5，超过 target 时除 1.5；重试成功当轮不会再增大学习率。上下限默认 1e-8 / 1e-3。这是本实现的保护与调度选择，不声称是论文原始定制 PPO 源码。

`kl` 是最终保留的策略变化；`max_attempted_kl` 是本轮所有尝试中的最大值；`update_retry_count`、`update_attempts`、`update_learning_rate` 和 `learning_rate` 分别记录重试次数、每次步长/KL、实际使用步长和下轮步长。每轮 optimizer_steps 只统计最终保留的更新。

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

## 本次排查与测试

核对论文附录 S3/S4 后修正两项明确偏差：将进度 .99 误解为群体成功率阈值、只前进不后退的全局 CSI；将 Critic 高度扫描误写成 XYZ 点坐标，导致 727 维而非 353 维。动作限幅仍保留，不截断总奖励。这些修正尚需服务器长训验证，不能由局部测试推断已收敛。训练须从头开始；旧 checkpoint 只用于下述冻结策略诊断。

激活环境后照常执行：

```bash
python train.py
```

每 50 轮输出摘要，PPO 拒绝更新和 CSI 新最低阶段立即输出。CSV 每轮保存，并新增更新前分布 KL 最大值、存储概率重算误差、策略 std 范围、更新后 KL 最大值及 p99。若更新前分布不一致，则中止并保存现场，避免混淆采样错误与优化器错误。

`step_diagnostics.jsonl` 每个控制步记录：观测四大组及本体五组最大幅度、采样/均值动作、std、奖励、最大位置误差、重置校验误差，以及按初始化帧分组的完成数/位置失败数/旋转失败数/终止进度。详细日志会增加运行开销。

原始动作超过 10、相邻轮奖励下降超过 .08 或 PPO 拒绝更新时保存 `anomaly_XXXXXX_原因.pt`，每类原因最多三个且同类间隔至少 25 轮，避免早期普通 KL 拒绝耗尽后期动作异常的记录额度；异常退出额外强制保存。文件包含当时策略/优化器/RNG、最近 96 步的环境 0 与最异常样本、当轮最异常三个环境的完整采样序列。包含完整 Actor/Critic 输入、原始动作、分布和概率、关节目标、接触标记、参考帧及物理状态。它是诊断现场，不是完整物理引擎状态，不保证精确恢复接触求解器。

每到新的最低初始化阶段保存 `curriculum_XXXXXX.pt`。checkpoint 保留各环境 phase；恢复时会重新初始化 episode。不要只回传 metrics：请保留对应 manifest、逐步日志、anomaly 和 curriculum checkpoint。

如果旧训练的切换前 checkpoint 还在服务器，可先测试冻结策略（不进行 PPO 更新）：

```bash
python diagnose.py --checkpoint output/genesis_runs/旧运行/checkpoint.pt --phases 0.85 0.80
```

此入口专门允许读取旧 727 维 Critic。每个 phase 分别测试确定性策略、带探索噪声策略、参考关节位置 PD 基线，输出 report.json 及完整逐步张量。参考 PD 不是动力学可行性的证明；如果也失败，应继续检查动作/场景/接触与执行器匹配。如果冻结策略在 .80 已出现大动作，可排除“必须先 PPO 更新才产生异常”的解释；如果冻结稳定但更新失败，则重点检查 PPO 审计数据。

首次 PPO 拒绝还额外保存 `ppo_rejection_first.pt`：更新前/尝试后的模型与优化器、完整 rollout、末状态和优化前 RNG，仅保存一次；若后续尝试 KL > 1，另存一次 `ppo_rejection_extreme.pt`。4096 环境下文件约数百 MB，便于脱离物理环境复现同一更新；不依赖反复重新训练：

```bash
python replay_update.py --bundle output/genesis_runs/本次运行/ppo_rejection_first.pt
```

请一并保留该文件。优先在同一服务器和相同依赖上重放；跨设备浮点结果不保证完全一致。

本次验证：24 项测试通过、2 项 CUDA 测试跳过；真实 Genesis CPU 4 环境/3 次 PPO 更新完成，重置 FK 最大误差 2.38e-7 m，观察到失败退回 .95、成功回到 .90。小批量三次 PPO 尝试均因 KL 超限回滚，该短测用于验证数据流和保护机制，不代表学习效果。完整采样重放的尝试 KL 与原值同为 0.07380037754774094。另以本地早期旧策略验证两个 phase、三种冻结对照模式各四步，确认入口与产物格式；并非服务器故障策略的复现。服务器 CUDA 长训仍待验证。

## 20261129-025333-521779 故障批次验证

5000 次迭代中 4368 次被旧外层保护整轮回滚，最后一次有效更新为 2621。外层曾降到 1e-6，但 RSL 的 adaptive 分支遇到大 KL 时使用 max(1e-5, lr/1.5)，可以反而抬高该学习率。两个控制器并存、没有同批次重试，使尾部敏感状态导致的整轮拒绝长期反复。

120000 条逐步记录的 reset 位置/关节/关节速度误差为零，根线/角速度误差低于 3e-8。最大动作 33.458 中策略均值为 33.278，说明存在真实策略外推失控，不能解释为高斯探索噪声。后500轮，从391帧开始的回合全成功，从369帧开始的成功率约10.6%，从347帧开始约30.7%，从326帧开始为零；总完成率50%不能当作完整动作已学会。

已使用上传的完整 batch 验证新 KL 控制器：first 批次从 2 次重试得到 KL=0.0214910563，extreme 批次经 1 次重试得到 KL=0.0083755469，均保留原始所有样本及 .04 阈值，保留全部40次优化步。重放在CPU进行，服务器CUDA原始记录分别为 .0435135737 和 1.1637148857；跨设备不保证排列和浮点结果相同。这证明这些故障数据存在可接受更新，尚未证明新策略长训收敛。奖励权重、观测归一化和动作参数化未在本次同时改动。

进一步直接记录了旧 RSL adaptive 的40次 optimizer.step：即使从 1e-6 开始，同一故障 batch 内实际学习率仍升到 3.8443359375e-5，最后回到 1e-5。这验证了“日志中的低学习率不等于批次实际使用的步长”，并非仅由源码推测。修复后的实际学习率在单次尝试内恒定。

新控制器真实 Genesis CPU 4环境/3轮短训的三次更新均成功保留，最终 KL 分别 .0270201、.0120023、.0200146，第一轮降低步长重试3次，后两轮无需重试。26项回归测试通过、2项CUDA测试跳过；CUDA长训未验证。
