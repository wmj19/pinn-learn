# Day 6: 反问题学习 PDE 参数

反问题不只学习函数 `u(x, t)`，还学习方程里的未知参数。这里让 `alpha` 成为可训练参数：

```text
u_t - alpha u_xx = 0
```

训练 loss 包含：

- PDE residual
- 初值条件
- 边界条件
- 少量观测数据 `data_loss`

命令：

```bash
conda run -n bj-forecast python experiments/day6_inverse_heat_1d.py --epochs 2000
```

关注输出中的 `learned alpha` 是否逐渐接近 `true alpha`。
