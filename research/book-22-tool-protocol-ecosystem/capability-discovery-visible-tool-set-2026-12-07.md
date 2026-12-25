# 能力发现与模型可见工具集：供应商行为与工程评测证据

研究日期：2026-12-07

适用范围：第二十二册第十章。核对 MCP 工具发现、OpenAI 与 Anthropic 的按需加载行为，以及如何为企业工具筛选设计可复核的任务评测。本文记录来源可支持的事实和边界，不记录章节修改过程。

## 检索范围

通过网页直接核对一手资料，检索主题包括 `OpenAI Responses tool_search hosted client-executed`、`Anthropic tool_search defer_loading`、`MCP 2026-07-28 tools/list cacheScope ttlMs` 和 `OpenAI evaluation best practices task-specific evals`。重点读取官方文档中的功能定义、支持范围、请求/响应行为和评测建议；没有运行任何生产流量实验，也没有比较供应商搜索质量。

## 来源与证据边界

| 来源 | 资料类型与核对位置 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| [OpenAI Tool Search](https://developers.openai.com/api/docs/guides/tools-tool-search) | 官方 API 文档；“Tool search types”“Hosted tool search”“Client-executed tool search”与兼容模型说明，核对于 2026-12-07 | Hosted 搜索由 API 在请求已声明的延迟工具中发现并返回子集；client-executed 搜索由模型提出查询、应用执行目录查找并返回定义。官方指南将前者用于候选范围已知的情形，将后者用于搜索依赖应用掌握的项目或租户状态等情形。当前文档说明 Responses `tool_search` 适用于 GPT-5.4 及后续模型。 | 不代表所有模型/API 有相同行为；不证明延迟发现一定降低完整请求成本、提升任务成功率或缩短时延；不代表模型可见工具已获得执行授权。支持范围会变化，接入时需重查。 |
| [Anthropic Tool Search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) | 官方 Messages API 文档；“How tool search works”“Deferred tool loading”“Limits and best practices”及模型兼容性说明，核对于 2026-12-07 | 当前文档列出 regex 与 BM25 两种搜索形式；搜索使用名称、说明、参数名称及参数说明。请求的 `tools` 数组仍需包含可发现工具的完整定义，`defer_loading` 控制完整定义何时进入模型上下文，而不是免除请求提交定义。 | 不代表 OpenAI、MCP 或其他 provider 必须采用相同字段、搜索机制或模型支持范围；文档中的上下文缩减比例是该产品的说明，不能外推到不同目录和业务工作负载。 |
| [MCP 2026-07-28 Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | 官方协议规范；“Capabilities”“Listing Tools”“Caching”，核对于 2026-12-07 | `tools/list` 返回面向当前请求方的工具集合，集合可变化并可依请求授权而不同；server 可声明 `listChanged`，并可提供 `ttlMs` 与 `cacheScope`。稳定列表顺序可帮助缓存。 | 不规定企业目录必须怎样检索或投影给模型；列表/缓存元数据不替代执行时的授权检查，也不保证目录变化能取消已发出的在途调用。 |
| [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 官方评测指南；“Types of evals”“Evals tips”“Design your eval process”，核对于 2026-12-07 | 评测应围绕具体应用任务，定义目标、数据集、指标并进行比较；数据应符合真实任务分布，且可结合持续评测和人工判断。 | 没有规定工具发现必须采用本章的候选召回、选择、业务结果、token 和延迟指标；也不提供本章示例数字或企业系统的性能结论。 |

## 评测解释边界

候选是否包含正确工具、模型是否选对、调用是否成功和业务状态是否正确，是可分开记录的阶段。章节中 40 条任务及其基线/筛选结果均是教学用假设数字，用于演示分母和故障定位；它们不是上述来源的实验结果，也不是本地或生产测量。实际比较需锁定模型/API、schema、提示和测试任务等条件，只改变待评估的筛选策略，并单独检查未授权能力暴露。

未核验任何企业私有 Registry 的召回质量、数据分布、租户隔离、工具目录新鲜度或搜索延迟；没有可据此推断的通用 top-k、缓存时限或目录规模阈值。
