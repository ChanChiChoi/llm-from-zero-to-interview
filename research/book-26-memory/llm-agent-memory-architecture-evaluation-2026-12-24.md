# 第 26 册前期调研：LLM Agent Memory 架构与评测补强

日期：2026-12-24

本批次联网调研聚焦 AI/LLM Memory 本身，作为跨学科 Memory 背景研究向工程问题本体的桥接材料。重点不是选型或市场综述，而是识别当前评测仍遗漏的能力和边界。

## 1. 被动召回不等于 Memory 能力

### 1.1 跨范围、跨内容和自演化评测

- 来源：[EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](https://arxiv.org/abs/2605.18421)
- 资料类型：Agent Memory benchmark。
- 回溯要点：将 Memory 按记忆范围（单回合/跨回合）和内容（知识型/执行型）区分；结果显示长上下文基线仍有竞争力，Memory 的收益依赖当前上下文不足、任务难度和记忆内容与任务结构的匹配，没有一种 Memory 形式在所有场景都稳定有效。
- 工程问题映射：必须有“无长期 Memory”“长上下文”“检索 Memory”“程序/经验 Memory”等对照；否则无法判断收益来自真正的记忆机制还是更多上下文/更强模型。
- 边界：benchmark 的任务分布不能代表所有现实 Agent；结果用于发现评测维度，不直接证明某种架构优劣。

### 1.2 结构组织是独立能力

- 来源：[Evaluating Memory Structure in LLM Agents](https://arxiv.org/abs/2602.11243)
- 回溯要点：很多长期 Memory benchmark 主要测事实保持、多跳召回和时间变化，却不测交易账本、待办列表、树等结构化记忆；模型可能能回答事实，却不能正确组织和维护结构。
- 工程问题映射：Memory 需要评测结构维护、约束保持、插入/更新/删除和结构内推理，不能只测“能否找到相关文本”。

## 2. Memory 必须进入行动链

### 2.1 记住和使用是两个问题

- 来源：[Mem2ActBench: A Benchmark for Evaluating Long-Term Memory Utilization in Task-Oriented Autonomous Agents](https://arxiv.org/abs/2601.19935)
- 回溯要点：现有评测多测试被动回答孤立事实，而工具型 Agent 更关键的能力是主动使用长期 Memory，选择正确工具并正确填充参数。测试结果显示当前系统在将 Memory 用于工具执行和参数落地方面仍不足。
- 工程问题映射：应区分写入、召回、采纳、参数绑定、工具执行、结果验证和错误恢复；Memory 命中不代表行动正确。

### 2.2 记忆结构与任务结构需要匹配

- 来源：[EvoMemBench](https://arxiv.org/abs/2605.18421)
- 回溯要点：知识型任务更适合检索型 Memory，执行型任务可能更需要程序/长期经验 Memory；Memory 形式与任务结构不匹配时，存储越多不一定带来收益。
- 工程问题映射：Memory 类型选择本身是问题；系统应识别任务需要事实、状态、规则、经验、计划、关系还是工具参数，而不是统一送入一个向量召回层。

## 3. 生命周期安全需要端到端评测

### 3.1 投毒从持久化到行动后果

- 来源：[MemSecBench: Tracking Agent Memory Poisoning from Persistence to Consequence and Repair](https://arxiv.org/abs/2607.27080)
- 回溯要点：基准将写入、持久化、执行影响和选择性修复作为同一链路，使用 Write—Execute—Forget 协议，并比较 Agent harness、Memory backend 和 LLM backend 组合；单点“是否拦截注入”不足以描述生命周期安全。
- 工程问题映射：Memory 安全需检查恶意语义是否进入、是否跨会话传播、是否影响工具行动、是否可定位和选择性修复；并需要因果归因以区分 Memory 层故障和模型层故障。
- 边界：公开 benchmark 的配置和攻击样本不代表所有生产威胁；结果主要支持生命周期评测框架。

## 4. 价值感知和异质 Memory

### 4.1 Memory 单元价值不是固定分数

- 来源：[MemLens: A Value-Aware Memory Management System with Interactive Analytics for LLM-based Agents](https://arxiv.org/abs/2607.25992)
- 回溯要点：候选 Memory 可能来自对话、推理痕迹、检索文档和工具输出；其价值依赖未来任务和与其他 Memory 的组合，研究使用边际贡献近似进行选择性保留和组织。
- 工程问题映射：Memory 价值不是静态 importance 字段；保留、摘要、淘汰和检索应考虑任务条件、组合依赖、成本、可解释性和用户/主体权益。
- 边界：价值估计依赖代理模型和合成任务，不能直接作为真实用户长期价值或治理正当性的证明。

## 5. 本批次新增的待研究问题

1. **Memory 增益归因**：需要区分长期 Memory 的真实收益、长上下文收益、模型能力收益和任务熟悉度收益。
2. **结构记忆能力**：事实召回正确不代表账本、待办、树、关系和状态结构维护正确。
3. **记忆到行动链**：写入、召回、采纳、参数绑定、工具执行、结果验证和恢复必须分段测量。
4. **类型—任务匹配**：事实、状态、程序、经验、计划、关系和工具参数可能需要不同 Memory 表示。
5. **安全生命周期**：投毒、跨会话传播、行动后果、归因和选择性修复必须联测。
6. **组合价值**：Memory 单元价值依赖查询、任务和其他 Memory，不能用固定分数永久决定保留。
7. **长上下文替代效应**：长期 Memory 可能只是改变上下文供给，需设置严格基线。

## 6. 工程本体补强建议

- `MEM-EVL`：增加无 Memory/长上下文/不同 Memory 类型基线，以及结构、行动和长期反馈指标。
- `MEM-RET` / `MEM-CON` / `MEM-ORG`：评测结构维护、组合价值、任务匹配和过期状态，而非只看相似度。
- `MEM-FUT` / `MEM-EXT`：把 Memory 使用落到工具参数、执行、验证和恢复链。
- `MEM-SEC` / `MEM-SRC` / `MEM-FOR`：使用 Write—Execute—Forget 生命周期审计投毒、归因、修复和行为遗忘。
- `MEM-CAP` / `MEM-OPS`：将容量、成本、价值、可解释性和主体权利一起纳入保留策略。

