# 第十二册第四章正文精修：研究证据

## 研究问题与范围

- 日期：2026-12-01。
- 读者任务：理解 coding 面试中的大模型张量与核心模块，能说清输入、执行步骤、检查方法、失败边界和资源取舍。
- 本轮重点：核验 GQA 的定义与实验主张；复查 Python heap API、PyTorch 2.15 attention API；寻找适合初学者的 attention 逐步讲解材料。
- 本轮编辑中的小数值均为教学设定，用于让读者手算和跟踪状态，不是模型实测或性能基准。

## 外部发现

| 主题 | 来源与证据 | 可支持的内容 | 边界 |
| --- | --- | --- | --- |
| Python Top-K | [Python 3.15.2 heapq 文档](https://docs.python.org/3.15/library/heapq.html#heapq.nsmallest)，nsmallest 说明段 | 返回最小的 n 个元素；n 较小时通常更合适，n 较大时完整排序更有效 | 复杂度与常数仍依赖实现和输入；不能把“更合适”写成任意规模下都更快 |
| PyTorch SDPA | [PyTorch 2.15 scaled_dot_product_attention 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)，函数说明、参考实现与警告段 | 布尔 attn_mask 中 True 表示参与 attention；提供 enable_gqa；函数会按传入的 dropout_p 使用 dropout；文档标为 beta | 不保证特定 fused backend 被选中，也不代表所有设备、shape、dtype 下性能相同 |
| GQA 定义与实验 | Ainslie 等，[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/)，摘要及实验范围 | GQA 使用介于 MHA 与 MQA 之间的 K/V head 数；论文报告其特定 uptraining 配方和实验中的质量/速度结果 | 论文结果限于作者的模型、训练和评测设置；不能保证任意 checkpoint 或任务都保持质量 |
| Attention 教学呈现 | [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)，scaled dot-product attention 与带注释实现部分 | 用 query/key/value、分数缩放、softmax 权重和 value 加权求和逐步连接数学形式与实现 | 这是教学实现，不是当前 PyTorch API 的规范；具体接口行为以当前版本官方文档为准 |
| PyTorch 版本 | [PyTorch 2.15 发布公告](https://pytorch.org/blog/pytorch-2-15-release-blog/)，发布时间 2026-10-28 | PyTorch 2.15 是当前资料集中采用的版本线 | 发布公告不证明本地环境已经安装该版本，也不证明示例在该版本运行 |

## 写作决定

- 自回归 loss 先用 token 对齐表和两位置的二分类 logits 追踪目标，再引入整批损失公式。
- causal mask 用三 token 可见性表连接到布尔矩阵和 past_len 接口；手写 attention 用单 query 的 Q/K/V 执行轨迹展示分数、缩放、softmax 权重和输出。
- GQA/MQA 先解释 head 共享关系，再用小配置计数 K/V 元素；把论文中的效果限定在作者实验范围，不外推成任意模型的质量保证。
- RoPE、采样、序列 log probability、DPO、LayerNorm/RMSNorm、SwiGLU、稳定 softmax、attention 复杂度和 KV cache 估算都先给可复算例子，再用公式概括。
- 继续保留必要公式与现有实现；不运行代码片段，也不把静态检查写成运行验证。原代码状态标注只在代码本身未变化且原验证条件仍匹配时保留。

## 待核边界

- 本轮未运行代码或测试。
- 公式源码与数值将做静态核对；目标平台实际渲染需按 PDF 交付链确认。未查看的渲染平台不标为通过。
- 小数值不应被转述为性能、质量或生产结果。
