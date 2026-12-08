# 第十八册第六章：RAG 产品资料复核（2026-12-04）

## 本轮核对

本章的核心是用可追溯证据链交付知识问答。本轮复核动态检索接口、评估平台状态和自动指标的范围，供正文更新和读者边界说明使用。

| 来源 | 本轮核实内容 | 证据边界 |
| --- | --- | --- |
| [OpenAI Retrieval 指南](https://developers.openai.com/api/docs/guides/retrieval) | 当前文档说明 vector store 文件会自动分块、生成嵌入并建立索引；支持文件属性过滤，并允许在特定 ranker 中调节语义与稀疏文本信号权重。 | 这是该供应商当前接口行为，不是所有 RAG 的通用最佳实践，也不证明过滤已经满足组织授权。参数和价格会变。 |
| [OpenAI API Deprecations](https://developers.openai.com/api/docs/deprecations) 与[迁移指南](https://developers.openai.com/api/docs/guides/evals) | 官方列出 Evals API 和 dashboard 于 2026-11-30 关闭；迁移文档将其标为已关闭。 | 只说明具体托管产品状态；团队仍能自有任务样本、判据和回归流程。 |
| [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 当前指南继续说明应用任务评估目标、数据、指标、比较和持续评估。 | 供应商工程建议，不能替代用户任务观察和领域人工复核。 |
| [Ragas Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) | 当前文档按回答断言能否由检索上下文支持来说明 Faithfulness。 | LLM/分类器评估结果依赖样本、上下文与评估器，不能视为生产正确率保证。 |
| [Ragas Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/) | 当前文档衡量相关片段在检索列表中的排序位置。 | 与本章的“相关上下文片段位置占比”不是同一统计量。 |
| [OWASP Prompt Injection](https://genai.owasp.org/glossary/prompt-injection/) 与[2026 LLM Top 10](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) | OWASP 当前说明直接和间接提示注入，并提供 2026 应用风险指南。 | 风险发现资料不构成产品安全认证；具体系统仍需独立威胁建模与服务端控制。 |

## 案例与实施边界

- 文档版本、客服任务、10 项小评估及其成本/延迟数字都是教学构造，不代表真实企业语料、API 账单或线上 SLO。
- 本轮仅阅读资料和静态编辑；未上传文档、建立向量库、运行 Ragas、调用模型/API 或测试访问控制。
