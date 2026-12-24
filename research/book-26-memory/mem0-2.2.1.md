# Mem0：论文更新算法与 Python 发行包的适用边界

2026-12-24，面向研究长期记忆写入策略的读者。按英文项目名定位 arXiv v1 和 PyPI 固定发行包，在原文及源码内检索 `NOOP`、`ADDITIVE_EXTRACTION_PROMPT`、`score_and_rank`、`add_history`。范围仅限以下两份一手材料，不推及托管平台。

- Chhikara 等，[Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/html/2504.19413v1)，2025-04-28，方法部分的提取与更新阶段。候选事实与相关旧记忆比较后选择 ADD、UPDATE、DELETE 或 NOOP。论文中的图变体及 LoCoMo 实验不能直接证明后续发行包的表现。
- Mem0，[mem0ai 2.2.1](https://pypi.org/project/mem0ai/2.2.1/)，2026-09-25，[文件及行号](../../projects-26-message-driven-memory-system/external/mem0/SOURCE.md)。同步默认文本路径选用追加式抽取；显式修改是另一条调用路径。排序函数以语义候选为遍历集合。删除函数向历史层传入旧值。静态证据能解释控制流，不证明模型遵循指令或生产数据已清除。

可迁移问题：判断系统是否更新事实，须分别观察写入动作、可检索集合和最终回答。只看提示词文件内出现了哪些动作，无法判定运行路径。
