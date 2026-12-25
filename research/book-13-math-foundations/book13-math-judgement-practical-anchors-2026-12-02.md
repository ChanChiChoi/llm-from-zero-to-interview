# 第十三册第十章：综合数学判断的讲解与工程证据

检索日期：2026-12-02。研究范围是用一个企业 LLM 项目串联训练损失、参数更新、偏好/行为代理和发布评估；重点核对方法定义、入门讲法入口和工程团队报告的实践边界。本条只记录外部知识与来源证据，不记录正文改写决定或进度。

## 检索范围

- 检索问题：怎样把 next-token loss、优化器状态、LoRA/PPO/DPO 和配对发布评估放到一个可追踪的工程案例中讲清；相关 API 和统计口径有哪些不可省略的条件。
- 检索入口：arXiv 原论文、NeurIPS 会议论文页、PyTorch 官方文档与教程、Hugging Face 课程、SciPy 官方 API、GitHub Engineering Blog。
- 检索词：causal language modeling shifted labels cross entropy course; PyTorch logits loss backward optimizer step tutorial; paired bootstrap same indices SciPy; LLM offline evaluation versioned dataset integration testing; Adam AdamW LoRA PPO DPO original papers.
- 来源取舍：论文与官方文档核对机制和接口；课程材料帮助确认可用的入门解释入口；工程博客只支持作者明确报告的工作流，不外推为所有产品的收益或最佳阈值。

## 从 next-token 任务走到 loss

- **Hugging Face NLP Course，How Transformers solve tasks**：[课程页](https://huggingface.co/docs/course/chapter1/5)。课程把 decoder-only 语言模型的任务说成根据左侧上下文预测下一个 token，并解释输入与标签错位后由 logits 和标签计算交叉熵。适合支持“上下文位置—目标 token—训练损失”这一教学对应关系；课程讲法不代表所有训练数据模板和 reduction 配置相同。
- **PyTorch 2.15 Beginner Basics，Optimization Tutorial**：[教程页](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)。用简单训练循环串起模型输出 logits、损失比较、反向传播写入梯度、optimizer step 改变参数和验证集观察。适合借鉴顺着一次更新讲机制；它是小型教学流程，不证明特定优化器对大模型任务更优。
- **PyTorch 2.15 `CrossEntropyLoss`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)。输入是未归一化 logits；整数标签下 `ignore_index` 不计入梯度与平均，权重和 reduction 会改变分母；概率标签对应另一种加权表达。接口定义不会替工程师选择按 token 还是按样本估计。

## 更新机制及低秩/偏好方法

- **Kingma 与 Ba，Adam (2014)**：[原论文](https://arxiv.org/abs/1412.6980)。Adam 使用梯度的一阶与二阶矩估计，并对零初始化造成的偏差作修正。论文实验支持其指定任务中的表现；不推出 Adam 对所有训练目标都优于 SGD。
- **Loshchilov 与 Hutter，Decoupled Weight Decay Regularization (2017)**：[原论文](https://arxiv.org/abs/1711.05101)；另核对 [PyTorch 2.15 AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)。在 AdamW 中 weight decay 不累积进 momentum 或 variance。该差异说明更新路径，不保证任意设置下泛化更好。
- **Vaswani 等，Attention Is All You Need (2017)**：[原论文](https://papers.neurips.cc/paper/7181-attention-isall-you-need.pdf)。原文描述 query-key 点积、除以 key 维度平方根、softmax 与 value 加权；解释缩放时使用独立零均值单位方差分量的推理，并用 mask 避免 decoder 查看后续位置。这些是机制和该论文架构表述，不是对所有实现细节的完整描述。
- **Hu 等，LoRA (2021)**：[原论文](https://arxiv.org/abs/2106.09685)。冻结预训练权重并学习低秩更新矩阵；作者报告的参数、显存和延迟比较属于论文列出的模型与设置。秩约束不能直接推导目标任务的质量或总系统成本。
- **Schulman 等，PPO (2017)**：[原论文](https://arxiv.org/abs/1707.06347)。方法在采样数据上优化 clipped surrogate，并允许多轮 minibatch 更新；原论文实验基于其 RL benchmark，不能把 clipping 当作整体策略变化的严格安全证明。
- **Rafailov 等，DPO (2023)**：[原论文](https://arxiv.org/abs/2305.18290)。在其偏好建模和 KL 约束假设下，可把奖励重参数化为当前策略相对 reference 的 log-probability 关系，并从偏好对形成直接优化目标。它省去显式 reward model 的训练流程，但仍受偏好数据、reference 与假设约束；作者的特定实验不能证明 DPO 在所有任务优于 PPO。

## 配对发布评估与工程流程

- **SciPy v1.18 `stats.bootstrap`**：[官方 API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)。`paired=True` 对多数组使用相同重采样索引；当前文档提供 percentile、basic、BCa 等方式，默认 BCa。它核对 API 语义，不会自动选择正确的独立/聚类单位；本章手写教学示例明确使用 percentile 方法，因此不能暗示与 SciPy 默认配置完全相同。
- **GitHub 应用科学团队，How to evaluate LLMs before production**：[工程复盘](https://github.blog/ai-and-ml/llms/how-to-evaluate-llms-before-production/)。作者描述其 secret-scanning 工作流把离线评估当作集成测试，在 prompt、model、dataset version、system configuration 发生变化时重复评测，并将离线证据作为进入线上实验的依据；文中也明确指出离线评估不证明所有生产场景表现。所述 false-positive 改善只属于其任务、数据与 guardrail 设置，不能迁移为合同助手收益或发布阈值。
- **第十三册第九章评估统计研究补充**：[配对 bootstrap、Wilson 区间、多重比较与线上实验来源记录](book13-statistical-evaluation-evidence-2026-12-02.md)。其统计方法证据与本章的综合评估内容相邻，复用范围限于明确记录的条件；不借此改变第十章的中心思想。

## 证据边界

课程材料可以提供机制讲解路径，但不能作为某种教学路径普遍有效的学习研究证据。原始论文给出方法定义及作者报告的实验范围；PyTorch、SciPy 文档仅定义特定版本接口。工程博客案例提供真实工作流线索，却不能替代目标系统的抽样设计、人工标签复核、线上风险护栏和成本测量。教学数字必须保留合成数据标识。
