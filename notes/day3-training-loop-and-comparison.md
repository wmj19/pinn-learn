# Day 3: 训练循环与对比实验

今天把训练过程抽象成：

```text
sample points -> model prediction -> PDE residual -> weighted loss -> optimizer step
```

重点观察：

- 采样点太少时，模型可能只在少数点附近表现好。
- 网络太窄时，表达能力不足。
- 学习率太大时，loss 可能震荡。
- loss 曲线下降不代表边界条件一定学得好，需要看解曲线。

命令：

```bash
conda run -n bj-forecast python experiments/day3_compare_poisson.py --epochs 600
```
