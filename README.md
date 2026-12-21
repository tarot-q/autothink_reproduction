# AutoThink L1 复现

对论文提示层现象的初步复现。

- 模型：DeepSeek-R1-Distill-Qwen-1.5B
- 数据：官方 math.json 的前 5 道题
- 提示：标准提示、省略号提示、强制不思考提示
- 省略号提示 40 次采样中有 25 次不思考（62.5%，5 道题的小样本结果）

本仓库只包含 L1 提示层复现，不包含 AutoThink 的三阶段强化学习。

代码：scripts/eval_modes.py
结果：results/
报告：report/
