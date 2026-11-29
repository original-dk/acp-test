# ACP 爬楼梯实验

使用 Genesis 和 RSL-RL 6.0.0 的 PPO 训练 ACP Stage 1，用 MuJoCo 查看参考动作。这是独立实验实现。本楼梯的续训策略已通过从第 0 帧开始的末级双脚落脚验证，训练步骤见 [训练说明](docs/genesis.md)。

## 安装

```bash
uv sync
source .venv/bin/activate
```

## 配置

默认使用 CUDA。训练参数在 `configs/genesis_stage1.yaml`，楼梯尺寸在 `configs/scene.yaml`。

默认直接引用同级 `../readable-mimic` 的源码和 G1 模型，不复制它的 data。如果存放位置不同，修改配置中的 `readable_mimic_root` 和 `asset_path`。

动作文件放在：

```text
data/raw/CMU__83__83_35_stageii.csv
```

这是 30 FPS 的 G1 动作，每行包含根位置 3 列、xyzw 四元数 4 列、关节角 29 列。动作文件不包含在 Git 中，服务器包中已包含当前这条动作。

## 准备数据和训练

```bash
python prepare.py
python train.py
```

默认 4096 个并行环境、5000 次更新，每 50 次更新打印一次。旧自写 PPO 模型不兼容，请重新训练。首次可先跑小规模检查：

```bash
python train.py --num-envs 64 --iterations 10
```

输出在 `output/genesis_runs/`，包含训练参数、奖励日志和 `checkpoint.pt`。

## 查看参考动作

```bash
python play.py
```

MuJoCo 窗口循环播放动作和三级楼梯。空格暂停/继续，鼠标调整视角，关闭窗口结束。这是运动学回放，不是训练策略控制。

保存视频：

```bash
python play.py --video output/reference.mp4
```

## 恢复训练和评估

把 `<run>` 替换为实际输出目录：

```bash
python train.py --resume output/genesis_runs/<run>/checkpoint.pt
python evaluate.py --checkpoint output/genesis_runs/<run>/checkpoint.pt
```

评估从动作开头运行真实 Genesis 物理，可加 `--video output/evaluation.mp4` 保存视频。

更多训练接口、奖励说明与实现差异见 [训练说明](docs/genesis.md)。
