# 第十七册第五章 Memory 系统研究记录

研究日期：2026-12-03

## 研究问题

- Agent 记忆如何区分当前任务状态、跨会话事实、外部资料与模型当前上下文？
- 写入、检索、时间更新、删除和工具动作分别需要哪些可检查环节？
- 现行框架文档对持久化、上下文选择和会话授权实际承诺了什么？
- 如何把研究基准转成初学者可理解、工程团队可执行的回归测试？

## 已核实的证据

| 来源 | 版本与核验范围 | 本章采用的事实 | 证据边界 |
|---|---|---|---|
| [Memory in the Age of AI Agents](https://arxiv.org/abs/2512.13564) | arXiv v2，2026-01-13 修订；摘要 | 综述把 Agent 记忆按 Forms、Functions、Dynamics 讨论，并指出简单的短期/长期二分不足以覆盖所有实现 | 这是综述的分类框架，不是标准或互斥存储模型 |
| [LongMemEval](https://arxiv.org/abs/2410.10813) | arXiv v2，2025-03-04 修订；摘要与全文入口 | 基准覆盖信息抽取、多会话推理、时间推理、知识更新、拒答；论文还按 indexing、retrieval、reading 拆分系统链路 | 数据集的任务和实验结果绑定论文配置；不能直接等同线上成功率 |
| [MemoryAgentBench](https://arxiv.org/abs/2507.05257) | arXiv v4，2026-06-28 修订；摘要 | 将能力拆为准确检索、test-time learning、长程理解和选择性遗忘 | 基准中的选择性遗忘不等于产品兑现全副本删除承诺 |
| [Mem2ActBench](https://aclanthology.org/2026.acl-long.370/) | ACL 2026 长文论文页与摘要 | 测试长期记忆是否用于工具选择和参数落地；论文数据与任务构造绑定该基准 | 样本构造比例和评测结果不是通用 Agent 成功率 |
| [AdaMem](https://aclanthology.org/2026.emnlp-industry.189/) | EMNLP 2026 Industry Track 论文页与摘要 | 按情境化记忆偏好控制写入，并用反馈更新策略；作者报告的实验中，模型仍难稳定执行选择性写入 | 数字只适用于论文的 persona、故事、抽取模型和反馈设置；偏好策略不提供访问授权 |
| [Generative Agents](https://arxiv.org/abs/2304.03442) | arXiv v2，2023-08-06 修订；摘要 | 记录经历，合成更高层反思，并动态检索以支持规划 | 实验对象为 Smallville 社会模拟，不证明真实项目事实的正确性 |
| [MemGPT](https://arxiv.org/abs/2310.08560) | arXiv v2，2024-02-12 修订；摘要 | 通过不同记忆层间的数据移动管理有限上下文 | 上下文管理本身不覆盖用户授权、记录更新和全副本删除 |
| [Reflexion](https://arxiv.org/abs/2303.11366) | arXiv v4，2023-10-10 修订；摘要 | 把任务反馈转成语言经验，写入情景记忆缓冲区供后续尝试使用 | 论文的各任务结果不证明任意自我总结可靠 |
| [LangGraph Memory 文档](https://docs.langchain.com/oss/python/langgraph/add-memory) | 官方动态文档，2026-12-03 访问 | 文档区分 thread 级短期状态与跨会话长期 store；持久化状态不意味着所有内容自动进入模型输入，调用模型的节点决定暴露哪些状态 | 这是该框架当前文档中的接口行为，不是所有框架的共同约定 |
| [OpenAI Agents SDK Sessions](https://openai.github.io/openai-agents-python/sessions/) | 官方动态文档，2026-12-03 访问；SQLite storage trust boundary | SQLite session ID 用于选择会话历史，不认证用户或授权访问；文档说明加密包装不验证历史完整性与顺序 | 范围限定在文档描述的 SDK/SQLite 行为；其他 backend 应逐一核实 |
| [LangChain Context Engineering](https://www.langchain.com/blog/context-engineering-for-agents) | LangChain 团队文章，2025-07-02 | 文章把上下文管理归纳为 write、select、compress、isolate，可用于检查信息怎样进入模型输入 | 这是工程团队的组织框架，不是统一标准或产品级效果证据 |
| [OP-Bench](https://aclanthology.org/2026.emnlp-main.1168/) | EMNLP 2026 论文页与摘要 | 将过度个性化拆为无关提及、重复和迎合，并在其基准中测量 | 只用来支持单独测试“有权读取但当前不该用”；不外推产品发生率 |
| [PS-Bench](https://aclanthology.org/2026.acl-long.1260/) | ACL 2026 论文页与摘要 | 研究无害个人记忆怎样影响模型判断有害请求意图，并在所测模型与框架中观察到安全退化 | 该论文的相对变化范围不能直接解释为线上风险率；本章只据此说明加入有/无记忆对照 |
| [OWASP 2025 LLM Top 10](https://genai.owasp.org/llm-top-10/) | OWASP 官方项目页，2026-12-03 访问 | 2025 风险清单包含 Prompt Injection、Sensitive Information Disclosure 等条目 | 它提供风险分类，不代替记忆数据模型、权限实现和删除验收 |

## 对正文讲解的影响

- 以 CI 版本混淆贯穿读取、筛选、记录、检索、更新、删除和评估；把记忆表示成带来源、范围、时间和状态的可追踪证据。
- 将短期/长期、功能、载体分开说明，避免把向量索引说成一种记忆功能。
- 用状态流程与表格呈现多阶段系统；不引入公式，因为本章中心是工程数据流与生命周期，不需要数学记号解释。
- 评估段落从基准结果列表转为可操作的回归维度，并说明分母、错误归因和上线信号。
- 保留对论文结论的条件限制，不把基准成绩写成所有产品的固定能力。

## 未验证边界

- 未复现任何论文基准或比较具体产品的 memory store。
- 未执行框架示例代码；本轮只核对文档声明，不把静态阅读写成运行验证。
- tombstone、幂等传播、摘要失效和备份重放是通用工程设计说明，不声称某一框架自动提供完整的跨副本删除保证。
- 未对所有外链做批量可达性检查，也未在目标 PDF 或网页环境中视觉检查排版。
