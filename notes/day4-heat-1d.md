# Day 4: 1D Heat Equation

示例方程：

```text
u_t - alpha u_xx = 0
u(x, 0) = sin(pi x)
u(0, t) = 0, u(1, t) = 0
```

精确解：

```text
u(x, t) = sin(pi x) exp(-alpha pi^2 t)
```

和 Poisson 不同，输入从 `x` 变成 `(x, t)`。因此自动微分需要分别取 `u_t` 和 `u_xx`。

命令：

```bash
conda run -n bj-forecast python experiments/day4_heat_1d.py --epochs 1500
```
