# 第 23 册第 36 章研究记录：数据平台与训练数据供给链路

研究日期：2026-12-02。本文记录本章新核验的技术证据与适用边界，不记录章节进度或修改历史。

## 核心发现

1. **文件格式和表格式是不同层次。** Parquet 是列式文件格式，面向高效存储与读取；Apache Parquet 也提醒不同读写实现的功能支持可能不同。[Apache Parquet overview](https://parquet.apache.org/docs/overview/)
2. **Iceberg snapshot 标识的是表在某时刻引用的数据文件集合。** 表 metadata、schema、partition spec、snapshot 和 manifest 共同描述表状态；snapshot retention/expiration 会从表元数据移除旧快照并允许数据文件清理。因此，仅保存一个 snapshot ID 不能保证其永久可用，还需数据保留和归档策略。[Apache Iceberg specification](https://iceberg.apache.org/spec/)
3. **Streaming、sharding 和 shuffle 的边界由具体实现定义。** Hugging Face Datasets 的 IterableDataset 支持分片和有限 shuffle buffer；缓冲区 shuffle 不是全局完全随机，epoch 变化和数据流状态也影响复现。PyTorch 的 IterableDataset 则要求用户正确处理多 worker 副本与分片。[Hugging Face Datasets streaming](https://huggingface.co/docs/datasets/en/stream)、[PyTorch DataLoader](https://docs.pytorch.org/docs/stable/data.html)
4. **Lineage 模型可以把执行与数据身份分开记录。** OpenLineage 以 Job、Run、Dataset 描述作业执行及输入/输出；Run 可发 START 与 COMPLETE/FAIL/ABORT 等事件，Dataset metadata 和本次输入/输出 facet 表达不同范围的信息。它允许扩展，不替代权限、内容存储或评估系统。[OpenLineage specification](https://github.com/OpenLineage/OpenLineage/blob/main/spec/OpenLineage.md)
5. **数据去重与评测隔离值得纳入流水线。** Lee 等人的研究在具体公开语料中观察到近重复和训练/测试重叠，并报告重复训练样本影响序列分布和记忆。该结果说明风险需要测量，不意味着所有重复都应删除，也不能据此设置一个通用重复率门槛。[Deduplicating Training Data Makes Language Models Better](https://research.google/pubs/deduplicating-training-data-makes-language-models-better/)
6. **脱敏不等于简单删掉几个显式字段。** NIST SP 800-188 建议依据数据使用目的和再识别风险评估脱敏方法；masking 单个标识符不一定足够，结构化与非结构化信息都可能带来识别风险。[NIST SP 800-188](https://csrc.nist.gov/pubs/sp/800/188/final)

## 适用边界

- Iceberg 是一个湖表格式实例；snapshot、schema evolution 与 retention 的具体行为以所用版本、catalog 和计算引擎支持为准。Parquet 不自身提供训练数据权限、dataset recipe 或完整 lineage。
- 表 snapshot、对象 checksum、处理 run、训练 dataset version 和训练输入流状态是不同身份；可复现训练需要按系统能力记录足够的交叉引用。
- Stream buffer shuffle 提供有限范围随机化，无法宣称全局随机；多进程/多 worker 下还要验证每个 worker 消费的数据不重复、不遗漏且符合 epoch 设计。
- 精确/近似去重会影响数据分布，删除决策应按来源、任务和质量目标评估；benchmark 污染风险也不等同于重复率。
- NIST SP 800-188 面向政府数据集去标识化治理，作为风险方法参考，不是对其他组织或司法辖区的法律解释。
- raw 层需要可追溯和访问治理，但保留期限、删除方式、用途与再使用规则由组织政策和适用要求决定；“原始数据永久保存”不是通用原则。
