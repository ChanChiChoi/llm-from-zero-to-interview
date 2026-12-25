# 第20册第16章故障诊断：当前资料与证据边界

检索日期：2026-12-07  
证据状态：source-backed。来源用于核对公开标准、SDK/框架合同和工程指南，不证明本仓库运行时采用了这些实现，也不代表实际线上故障统计。

## 研究问题与范围

本章以一项教学构造的登录重定向故障为主线：Agent 读取文件后，用户在同一工作区修改了文件；Agent 依据旧内容生成补丁，写入工具又覆盖较新的修改；测试只覆盖简单路径。研究问题是怎样保留并发修改、如何区分用户要求/运行记录/真实状态/验收证据，以及工具超时和轨迹缺失时应查询什么事实。

本轮复核了条件写入标准、URL 查询参数与重定向安全资料，并更新核对 OpenAI Agents Python SDK、Google ADK、Google Agents CLI、LangGraph、OpenTelemetry 和 Google SRE 的当前公开资料。未运行 SDK、云服务或示例项目。

## 直接来源支持的内容

| 本章内容 | 来源支持 | 边界 |
|---|---|---|
| 对已经读取的资源做条件写入可以防止并发覆盖。 | RFC 9110 §13.1.1 定义 If-Match 条件，并说明其常用于并发修改时避免 lost update；条件不满足时 origin server 不得执行请求，通常响应 412。 | 本章将同一思想用于文件编辑工具的版本/摘要比较，是设计类比；该工具不一定使用 HTTP、ETag 或 412。 |
| URL 中作为另一个参数值的页面地址需要正确序列化。 | MDN URLSearchParams 文档说明其序列化 query 参数时执行百分号编码；OWASP 指出未经验证的用户可控重定向目标可能把用户带到恶意站点。 | 具体框架的 URL API、编码规则和允许目标集合需按应用核对；查询参数编码不能取代 redirect destination 校验。 |
| OpenAI Agents Python SDK 的 guardrail 保护范围有区别。 | SDK 文档说明 input guardrail 的链首位置和 parallel/blocking 执行差异；tool guardrail 的 FunctionTool 流程单独描述，当前文档列出 ShellTool、ApplyPatchTool 等 built-in execution tools 不进入该 FunctionTool guardrail pipeline。 | 只说明当前 Python SDK 的公开行为。其他语言 SDK、版本和自定义执行器需单独确认；不能用 guardrail 概念替代应用策略与 OS/容器隔离。 |
| Trace 暂时未出现在 dashboard 不等于动作未执行。 | Agents Python SDK tracing 文档说明默认 processor 后台批量导出，长任务结束后 dashboard 可能稍后显示；可在 trace context 关闭后调用 flush。文档同时说明 batch export 失败时该批可能被丢弃。 | SDK 文档描述该 tracer 的导出行为；需按 tracer、配置、网络、保留、账号和采样确认具体实例。工具和业务状态应从执行环境或服务端查询。 |
| timeout 与重试边界必须对应具体运行层。 | Agents Python SDK models 文档把 ModelSettings.timeout 定义为单次模型调用 attempt 的时限，不覆盖整次 Agent run、function tool 或 retry backoff；其 retry API 暴露 replay_safety 为 safe/unsafe/unknown 并有额外限制。 | 这是该 SDK 的公开语义，不应推广到其他 provider、工具执行器或 Harness。 |
| 跨框架 retry 可能重复节点中的外部副作用。 | LangGraph Fault tolerance 文档说明 retry 从节点函数开头重新执行，checkpoint 不包含节点内副作用；幂等键需在副作用前持久化，缺少回执应保持 unknown 并查询 provider。 | 外部操作是否真的幂等取决于 provider 的合同与实现；该文档不能证明其他 framework 的恢复语义。 |
| 调试失败样本可以进入固定评估和比较循环。 | Google Agents CLI 指南描述复现输入、保存为 eval case、读取 metric/trace、修复后重跑和对比；ADK v1.24.0 Environment Simulation 支持拦截工具调用、注入固定响应/错误/延迟及用 random_seed 固定概率注入。 | 这是当前文档中的 CLI/ADK 能力。若用 LLM mock strategy 生成回复，响应可能受模型影响；模拟不会验证真实服务集成。 |
| 日志应按数据内容和运行设置处理。 | ADK Logging 当前文档说明 structured GenAI logs 默认省略 prompt 内容，但可配置内容记录；Python DEBUG 可显示完整 LLM prompts、详细 API 响应和内部状态。OpenAI Agents SDK 也说明 generation/function spans 可捕获敏感输入输出。 | 具体内容取决于 SDK、log level、插件和部署配置。文档不能证明本地日志当前有哪些字段。 |
| 被恢复的中间错误与最终操作结果应区分。 | OpenTelemetry Recording errors（Development）建议，已重试或处理成功的错误不应作为该成功 operation 的错误记录。 | 这是仍在 Development 的通用遥测语义建议，不是 Agent 专用验收标准。 |
| 事故协调和故障修复不是同一个职责。 | Google SRE Workbook 说明 incident resolution 是减轻影响/恢复服务；incident management 还包括协调响应人员和沟通。 | 这是其生产组织实践示例，不是所有企业的固定流程。 |

## 来源卡

- RFC Editor：[RFC 9110 §13.1.1 If-Match](https://www.rfc-editor.org/rfc/rfc9110#section-13.1.1)，访问日期 2026-12-07。
- MDN：[URLSearchParams](https://developer.mozilla.org/en-US/docs/Web/API/URLSearchParams)，访问日期 2026-12-07。
- OWASP：[Unvalidated Redirects and Forwards Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Unvalidated_Redirects_and_Forwards_Cheat_Sheet.html)，访问日期 2026-12-07。
- OpenAI Agents Python SDK：[Guardrails](https://openai.github.io/openai-agents-python/guardrails/)、[Tracing](https://openai.github.io/openai-agents-python/tracing/)、[Models: timeouts and runner-managed retries](https://openai.github.io/openai-agents-python/models/)，访问日期 2026-12-07。
- Google ADK：[Logging](https://adk.dev/observability/logging/)、[Environment Simulation](https://adk.dev/evaluate/environment_simulation/)，访问日期 2026-12-07。
- Google Agents CLI：[Debug a failing agent](https://google.github.io/agents-cli/guide/debugging/)、[Evaluation guide](https://google.github.io/agents-cli/guide/evaluation/)，访问日期 2026-12-07。
- LangGraph：[Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)，访问日期 2026-12-07。
- OpenTelemetry：[Recording errors](https://opentelemetry.io/docs/specs/semconv/general/recording-errors/)，访问日期 2026-12-07；页面状态为 Development。
- Google SRE：[Incident Response](https://sre.google/workbook/incident-response/)，访问日期 2026-12-07。

## 教学构造和未验证边界

- 登录重定向、文件版本 h0/h1/h2、用户并发修改和测试遗漏均为教学构造，不是生产事故记录。
- h0/h1 版本摘要和拒绝旧版本写入是通用工程模式示例；实际工具可能使用 revision、ETag、哈希、文件锁或其他条件写入机制。
- query 参数示例展示值序列化，不构成完整 URL 校验实现；允许相对路径或主机名的业务规则必须由具体产品定义。
- 本章中的 trace 事件、文件快照、服务端状态、验收器和操作编号是建议的诊断证据类别，不表示任何一个框架都会自动提供所有字段。
- 新增比较写入和回归建议是从 RFC 的并发更新合同映射到教学案例；未在仓库实现并运行。SDK 文档事实亦未通过本地复现。
- 调试材料说明工具或工作流能做什么，不证明其提高所有读者的学习效果或适用于每个生产环境。
