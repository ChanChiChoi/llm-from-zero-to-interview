# 第十九册第九章：RAG 证据链与风险评估来源

核查日期：2026-12-04。下列来源用于核对检索、引用、权限和 RAG 安全评估的概念与当前工具行为；它们不提供本书合成案例的线上成功率。

## 当前工具文档

- [OpenAI Retrieval API](https://developers.openai.com/api/docs/guides/retrieval)说明 vector store file 的属性过滤能力，可在 semantic search 前按比较条件或 AND/OR 组合筛选。该接口只提供过滤操作；身份认证、ACL 来源可信度、权限快照和授权决策仍由应用负责。
- [Ragas Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)将 Context Precision 描述为检索结果中相关 chunk 排序靠前程度的指标，并按相关项出现位置计分；其 ID Based Context Precision 则比较检索 context ID 与 reference context ID。本章自定义的“集合证据精确率”不计算排序，因此需与 Ragas 同名指标区分。
- [Microsoft GraphRAG 仓库](https://github.com/microsoft/graphrag)将 GraphRAG 描述为研究项目，提示项目主要处于维护阶段、不继续实现新功能，并提醒索引操作成本较高。该状态来自动态仓库页面，后续采用前仍应重新核对。
- [OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/initiatives/top-10-for-llm-and-genai/)当前风险类别中分别列出 prompt injection、sensitive information disclosure 与 vector and embedding weaknesses。它是社区威胁识别指南，不是目标系统的安全认证或法律判断。

## 论文和安全评估

- [FORCEBENCH: Relevant Is Not Warranted](https://arxiv.org/abs/2605.28044)以固定引用片段和证据力度不同的 claim 构造 198 对诊断样本，检查关系、情态、范围、时效和数字具体性等维度。论文中的 judge 结果只支持评估设计和边界讨论，不能推断生产引用错误率。
- [Overcoming the Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM Systems](https://www.usenix.org/conference/usenixsecurity26/presentation/chang-hongyan)研究恶意内容在自然查询下的可检索性，以及检索后对 RAG/Agent 行为的影响；论文使用公开 benchmark 和合成语料，并说明未探测真实生产部署。研究说明攻击需要经过“进入 context”这一环节，攻击成功率不能泛化为任意企业知识库风险率。
- [RAG-Safety-Bench](https://aclanthology.org/2026.emnlp-main.2246/)以 non-RAG、检索到含答案文档、相关但不含答案文档、随机安全文档四种条件隔离检索上下文对安全行为的影响，并报告五个开源模型的结果。结论绑定其模型、数据集和评测协议。
- [RAG 原始论文](https://arxiv.org/abs/2005.11401)将参数记忆与外部非参数记忆结合，支持 provenance 和外部知识更新的架构解释；论文实验任务和索引设置不等于企业 RAG 质量保证。

## 版本和推断边界

工具文档可能持续更新，正文应保留查询日期和实现版本。ACL、缓存隔离、排序、引用支持和文档 freshness 是端到端系统性质，不能由某个 vector store 的 filter API 或离线 benchmark 单独证明。本章 9.2、9.16 的数据是构造的教学样本，只用于展示证据回放和分母计算。
