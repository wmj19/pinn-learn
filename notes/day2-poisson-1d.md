# Day 2: 1D Poisson 方程

示例方程：

```text
u''(x) = -pi^2 sin(pi x), x in [0, 1]
u(0) = 0, u(1) = 0
```

精确解：

```text
u(x) = sin(pi x)
```

在代码中 residual 写成：

```text
r(x) = u_theta''(x) + pi^2 sin(pi x)
```

如果网络完全学对，则 `r(x) = 0`。

命令：

```bash
conda run -n bj-forecast python experiments/day2_poisson_1d.py --epochs 1000
```
