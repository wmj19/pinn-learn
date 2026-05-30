# pinn-learn

一个 7 天学习 Physics-Informed Neural Networks (PINN) 的手写 PyTorch 仓库。

目标不是先学会某个 PINN 框架，而是先把最小 PINN 亲手写出来：网络如何表示解、自动微分如何得到 PDE residual、边界条件和初值条件如何进入 loss，以及训练失败时应该观察什么。

## 环境

本仓库默认使用已有 conda 环境 `bj-forecast`。

```bash
conda activate bj-forecast
```

或者不激活环境，直接运行：

```bash
conda run -n bj-forecast pytest
```

已验证依赖：

- Python 3.12.12
- PyTorch
- NumPy
- Matplotlib
- pytest

## 仓库结构

```text
src/pinn_learn/      PINN 核心代码：MLP、自动微分、PDE 问题、训练循环、画图
experiments/         每天的可运行实验脚本
notes/               每天学习笔记、公式和观察记录
tests/               自动微分、PDE residual、训练和实验脚本测试
outputs/             训练曲线和预测图，默认不提交到 git
```

## 快速开始

运行测试：

```bash
conda run -n bj-forecast pytest
```

运行 1D Poisson 方程实验：

```bash
conda run -n bj-forecast python experiments/day2_poisson_1d.py --epochs 1000
```

运行 1D Heat Equation 实验：

```bash
conda run -n bj-forecast python experiments/day4_heat_1d.py --epochs 1500
```

运行反问题实验，学习扩散系数 `alpha`：

```bash
conda run -n bj-forecast python experiments/day6_inverse_heat_1d.py --epochs 2000
```

输出图片会写入 `outputs/`。

## 7 天路线

1. Day 1：仓库骨架、MLP、PINN loss 的三个来源。
2. Day 2：自动微分和 1D Poisson 方程。
3. Day 3：通用训练循环，比较采样点数、网络宽度、学习率。
4. Day 4：1D Heat Equation，加入时间维度、初值条件和边界条件。
5. Day 5：失败案例分析：loss 权重、采样不足、激活函数、边界条件。
6. Day 6：反问题：用少量观测数据反推 PDE 参数。
7. Day 7：整理 README、运行命令、结果图和学习总结。

## 核心接口

- `MLP(layers, activation="tanh")`
- `grad(y, x)`
- `second_grad(y, x, component=0)`
- `Poisson1D`
- `Heat1D`
- `InverseHeat1D`
- `TrainConfig`
- `train_pinn(problem, model, config)`
- `plot_loss(...)`
- `plot_poisson_solution(...)`
- `plot_heat_slice(...)`

## 学习建议

每一天先读 `notes/day*.md`，再运行对应实验。不要只看最后的 loss，也要看预测曲线和 residual 的定义是否真的对应 PDE。PINN 学习最容易卡住的地方不是 PyTorch 语法，而是“物理方程如何变成可优化的 loss”。
