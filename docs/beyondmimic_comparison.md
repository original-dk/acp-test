# BeyondMimic 核对记录

核对仓库：HybridRobotics/whole_body_tracking，提交 `9db915838b17785c6fec90c91fe80b95b147e1bd`。源码仅下载到忽略的 third_party/beyondmimic 供检查；训练不依赖 Isaac Lab，也不导入该仓库。

| 项目 | BeyondMimic G1 | 当前 ACP 实验 |
|---|---|---|
| Actor/Critic | MLP 512/256/128，ELU | 相同隐藏层；输入为接触条件 Actor 和特权 Critic |
| 观测归一化 | G1 配置 empirical_normalization=True | 当前未启用经验归一化；只设置有限观测边界，二者不等价 |
| 动作尺度 | 每电机 0.25×effort_limit/stiffness | 沿用 ACP 固定 0.25 rad 缩放 |
| 身体位置奖励 | 每身体平方位置误差取平均，再用 std=0.3 的指数核 | ACP 九部位误差求和，核尺度 1；不能直接共用权重 |
| 其他跟踪奖励 | anchor 位置/姿态、身体姿态/线速度/角速度 | ACP 根状态、关节、接触标签和接触部位位置 |
| 终止 | anchor 高度、投影重力差、末端高度偏差 | 当前根位置/姿态偏差和低高度；另有异常物理状态检查 |
| 仿真频率 | 200 Hz，4 倍 decimation | 相同，策略为 50 Hz |
| 正则项 | action_rate_l2、joint_pos_limits、undesired_contacts | ACP Table 3 的正则项，含二阶动作变化和身体加速度 |

动作边界、观测边界、关节目标投影及物理状态检查是本实验为解决已观察到的采样爆炸增加的实现约束，不声称它们逐项来自 BeyondMimic 或 ACP 论文。奖励权重暂未改成 BeyondMimic 配置；经验归一化和完整身体姿态/速度奖励也未迁入，不能将当前实验称为 BeyondMimic 复现。

## 本次采样通道修复

策略产生的原始 Gaussian 动作保留在 RSL-RL storage 中，用于正确计算 log probability。进入环境后先限制在 ±10，再将对应关节目标限制到模型关节范围；动作变化奖励和上一动作历史使用最终实际施加的偏移。当前参考动作所需的最大归一化偏移约 5.35，未超出 ±10。

观测在有限值检查后限制到 ±100。每个物理子步检查非有限状态和明显异常的根位置、速度及关节状态；异常时终止训练并报错，不将损坏的 rollout 用于 PPO。物理检查是本实验诊断阈值，不是 BeyondMimic 的任务终止条件。

新增日志：proposed_action_max、applied_action_max、action_clip_fraction、observation_clip_fraction。它们用于检查原始策略输出是否异常，不通过裁剪总奖励隐藏异常。限幅并不保证策略一定能够学习或收敛；真实策略的发散路径仍应通过故障前 checkpoint 重放确认。

## 源码位置

- [G1 PPO 配置](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py)
- [奖励函数](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py)
- [奖励和终止配置](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py)
- [G1 电机与动作尺度](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/robots/g1.py)
