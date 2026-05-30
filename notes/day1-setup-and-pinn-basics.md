# Day 1: 仓库骨架与 PINN 基本想法

PINN 的核心是用神经网络 `u_theta(x)` 表示未知函数解，然后把物理方程写成 loss 的一部分。

最小 PINN loss 通常包含三类项：

- `residual_loss`: PDE 在采样点上是否成立。
- `boundary_loss`: 边界条件是否满足。
- `initial_loss` 或 `data_loss`: 初值条件或观测数据是否满足。

今天的目标：

1. 确认 `bj-forecast` 环境可运行。
2. 理解 `MLP([input, hidden, output])` 是解函数的近似器。
3. 运行 `experiments/day1_mlp_smoke.py`，看网络输入和输出的形状。

命令：

```bash
conda run -n bj-forecast python experiments/day1_mlp_smoke.py
```
