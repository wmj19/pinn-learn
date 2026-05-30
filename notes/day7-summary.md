# Day 7: 整理与复盘

今天的目标不是继续加复杂模型，而是把已有结果整理清楚：

1. 确认 `pytest` 通过。
2. 为 Day 2、Day 4、Day 6 生成结果图。
3. 在 README 中记录运行命令和学习路线。
4. 回答三个问题：
   - PDE residual 是如何从方程变成 loss 的？
   - 边界条件和初值条件分别在哪里进入训练？
   - PINN 失败时，我应该先检查哪些图和 loss 项？

验证命令：

```bash
conda run -n bj-forecast pytest
```
