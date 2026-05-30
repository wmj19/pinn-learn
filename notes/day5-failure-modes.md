# Day 5: 失败案例分析

PINN 不稳定时，通常不是只有一个原因。今天重点看三个现象：

- `boundary_loss` 权重太小：PDE residual 可能下降，但边界条件被破坏。
- collocation points 太少：模型可能在采样点附近看起来不错，整体泛化差。
- 训练步数不够或学习率不合适：loss 下降慢，解曲线仍然偏离精确解。

命令：

```bash
conda run -n bj-forecast python experiments/day5_failure_modes.py --epochs 500
```

建议对比每个 case 的 `loss.png` 和 `solution.png`。
