# 第十四册第四章：Dataset 与 DataLoader 锚点式精修（2026-12-02）

## 章节契约与教学锚点

- 依据本册《简介.md》《目录.md》确认范围：单样本到 batch 的 shape/padding/shift/有效目标，Dataset 与 collate 分工，sampler/worker/rank 的覆盖和顺序，以及从等待时间、内存和有效 token/s 判断数据瓶颈。本轮未查阅旧 progress 记录来决定跳章或删减；未找到本章专属章节设计文件。
- 按写作规范 02，将两条合成 causal LM 样本 A、B 作为主锚点：先看单条记录，再手算 padding 后的 `input_ids`、`attention_mask`、`labels`，最后核对 next-token 的有效目标数。公式在可观察的 batch 之后用于归纳一般规则。
- 组合使用样本/输出追踪、调用链表和计算式：第 4.13 节沿 Dataset key → sampler → DataLoader → `collate_fn` → 训练循环解释对象职责；第 4.15 节把 A、B 扩成六条变长序列，复用来核验分桶和分布式采样。IterableDataset worker 分片、packing 和性能参数保留与其机制相符的局部例子。

## 研究证据

- 本轮 API 语义、loss ignore/reduction 口径、模型内部 label shift 示例及性能测量边界记录在[数据加载实践核验](../../research/book-14-pytorch-deep-learning-engineering/book14-dataset-dataloader-practical-anchors-2026-12-02.md)。接口事实以 PyTorch 2.15 版本文档为准；Transformers GPT-2 内部 shift 只作一个具体实现的例子，不推广为通用 PyTorch 约定。
- 新增的交叉熵说明区分普通有效 token 平均和启用 class weight 后按目标类别权重归一化；全忽略目标 batch 被标为需要显式跳过或报错。
- length bucket 的 padding ratio 被限定为槽位占用指标，不直接等于实际 FLOPs 或 wall-clock 收益；性能参数要求目标数据、硬件和版本下测量。

## 正文调整

- 第 4.1.1 节先从 A、B 样本输出和 shift 后标签讲清 shape、mask 和有效目标，再引入 Dataset 映射、collate contract、padding 利用率和 rank 集合公式；保留必须的机制与条件，改变讲解顺序。
- 第 4.6 节解释 `-100` 只影响 loss target，不替代 attention mask，也不修复 shift 错位；公式明确有效目标非零及 class-weight 分母条件。
- 第 4.10 节把六条长度的 padding 对比改为可逐行检查的表格，并说明槽位节省不等同实测加速。
- 第 4.12 节保留 `DistributedSampler` 补样/丢尾及 DataLoader 尾批两层决策，手算 rank 结果，避免用“各 rank 一定不重复”概括。
- 第 4.13 节删除与主例割裂的字符取模伪 tokenizer 完整代码，改成主例的组件调用链；完整可运行审计代码保留在第 4.15 节。
- 未改章节标题和层级；第 4.19 节补入 CrossEntropyLoss 与 GPT-2 标签接口来源。

## 校验与待办

- 本轮不运行代码样例或测试。新增/重排正文按静态审阅；第 4.15 节及其他原有代码块保留其已有验证日期和环境标签，不扩张为本轮复验结论。
- `git diff --check` 通过；标题层级未改；反引号/波浪线围栏和行内美元定界均成对；章节相关本地路径和研究记录链接均存在。逐式检查了本章 math 源码、A/B 的有效目标计数、分桶 padding 数和 `DistributedSampler` 补样/丢尾算例。
- 本轮没有运行代码样例或测试。GitHub/PDF 公式目视检查仍为待办；未查看的平台不标记为通过。
