# 第 26 册：Agent Memory 安全与组织记忆原始资料

更新时间：2026-12-23

## 1. Agent Memory 安全生命周期

### 1.1 MemSecBench

- 来源：[MemSecBench: Tracking Agent Memory Poisoning from Persistence to Consequence and Repair](https://arxiv.org/abs/2607.27080)
- 研究对象：记忆投毒从写入、持久化、执行影响到选择性修复的完整生命周期。
- 关键记录：基准不是只问“能否防住一次注入”，而是跟踪恶意语义是否持久化、是否在后续任务产生行为后果，以及是否能够选择性修复。
- 工程问题：写入安全、跨会话传播、下游执行影响、选择性删除和修复必须作为一个链路评测，不能分成互不关联的单点测试。

### 1.2 The Misattribution Gap

- 来源：[The Misattribution Gap: When Memory Poisoning Looks Like Model Failure](https://arxiv.org/abs/2605.22842)
- 研究对象：记忆层攻击导致 Agent 行为异常，但诊断系统把责任归因给模型。
- 关键记录：当来源血缘丢失后，普通文档可能在后续上下文中被当成规范性权威。
- 工程问题：必须支持因果归因、来源追踪、跨会话信息流审计和反事实诊断；否则修错组件会让污染持续存在。

### 1.3 MemoryDojo

- 来源：[MemoryDojo: Benchmarking Poisoning Through LLM Agent Memory](https://arxiv.org/abs/2611.09721)
- 研究对象：多会话、长时程 Agent Memory 的投毒传播和架构差异。
- 工程问题：不同记忆架构的攻击面不同，不能只做单一 Memory 后端的安全测试；需要跨 Agent harness、Memory backend 和 LLM backend 的组合矩阵。

### 1.4 Execution-state unlearning

- 来源：[Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents](https://arxiv.org/abs/2609.04875)
- 研究对象：删除一条记忆后，摘要、工具计划、KV cache 和后续状态是否仍然携带目标信息。
- 工程问题：删除明文记忆不等于系统行为已经忘记；需要定义“行为上的遗忘”、派生状态追踪和选择性重放。

## 2. 组织记忆与团队认知

### 2.1 Organizational memory and knowledge management

- 来源：[Managing Knowledge in Organizations: A Nonaka’s SECI Model Operationalization](https://pmc.ncbi.nlm.nih.gov/articles/PMC6914727/)
- 关键记录：组织记忆包括过去经验和事件的存储、组织、系统化与检索；隐性知识需要通过对话、抽象、符号化和反思转为可共享形式。
- 工程问题：企业 Memory 不只是索引文档，还要处理隐性知识外显、经验复盘、知识黏着在个人身上、离职造成的知识丢失。

### 2.2 Transactive memory systems

- 来源：[Developing team cognition: A role for simulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5510246/)
- 关键记录：团队的交互记忆系统包含专业化、可信度以及协调检索三个维度；团队不仅要知道“是什么”，还要知道“谁知道什么”。
- 工程问题：企业 Memory 应记录知识持有者、来源角色、可信度和检索路径，而不是把所有知识压成一个无主体的向量空间。

### 2.3 Intentional forgetting in organizations

- 来源：[Intentional Forgetting in Organizations](https://pmc.ncbi.nlm.nih.gov/articles/PMC5799275/)
- 关键记录：组织要实施新流程，往往不仅需要学习新知识，还要消除旧流程的检索线索和惯性。
- 工程问题：记忆删除和旧规则失效不只是一条记录的删除，还要清理能够继续触发旧行为的线索、模板、例程和摘要。

### 2.4 Knowledge retention and transfer

- 来源：[Conceptual framework for management or transmission of knowledge in companies](https://pmc.ncbi.nlm.nih.gov/articles/PMC10116858/)
- 关键记录：知识保留、知识转移和知识共享是不同过程；知识可能存在，但没有被正确转移或没有被团队采用。
- 工程问题：Memory 的“可召回”不能等于“被组织理解和使用”；需要区分存储、发现、理解、采用和反馈。

## 3. 本批资料新增的工程命题

1. 记忆安全必须按写入—持久化—执行—修复全生命周期评测。
2. provenance 丢失会产生“误归因间隙”，让记忆层攻击看起来像模型故障。
3. 删除必须覆盖执行状态、摘要、计划、缓存和行为，而不只是数据库记录。
4. 组织 Memory 需要建模“谁知道什么、为什么可信、如何找到他/它”。
5. 组织遗忘必须清除旧行为的检索线索，而不只是删除旧文本。
6. 知识存在、知识可发现、知识可理解和知识被采用是不同指标。

