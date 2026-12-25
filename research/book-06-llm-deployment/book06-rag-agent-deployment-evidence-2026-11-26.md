# 第六册第九章：RAG 与 Agent 部署证据补充

核对日期：2026-11-26

本记录只保存动态接口和研究事实及其边界；章节教学路径和修改记录见 `progress/book-06-llm-deployment/book-06-chapter-09-review-2026-11-26.md`。

## 当前工具调用接口

- [OpenAI Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)：Responses API 通过 `programmatic_tool_calling` 启用程序化调用，并由每个工具的 `allowed_callers` 控制可直接调用、可由程序调用或两者都可调用；Agents API 当前默认启用该能力。官方说明程序在新建的隔离 V8 runtime 中执行，提供 JavaScript，但不提供 Node.js、包安装、直接网络、通用文件系统、子进程或跨程序持久状态。
- 程序化编排不会改变工具自己的执行位置：函数工具仍由应用服务执行。文档要求应用对每次工具调用检查参数和权限，高影响动作仍需应用侧审批，并建议从直接调用基线出发，比较正确性、完整度、证据覆盖、token、延迟、成本、重试恢复和安全结果。
- [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling) 与 [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)：用于核对当前工具调用和结构化输出 API 的入口。输出符合 schema 只说明格式约束满足，不能替代资源归属、业务权限和下游提交校验。

## 间接提示注入研究

- [Overcoming the Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM Systems](https://www.usenix.org/conference/usenixsecurity26/presentation/chang-hongyan)：作者把恶意内容拆为用于命中自然查询的 trigger fragment 与承载攻击目标的 attack fragment；论文报告在 11 个 benchmark、8 种 embedding 模型上的恶意片段检索率接近 100%，并报告一个邮件摘要多 Agent 设置中单封投毒邮件使 GPT-4o 外泄 SSH key 的成功率超过 80%。
- 这些结果绑定论文测试的 benchmark、embedding、模型和多 Agent 工作流，不能解释为任意 RAG/Agent 系统的普遍攻击成功率。研究指出检索本身是安全边界的一部分；工程上应同时控制文档来源、索引范围、上下文入口、数据读取权限和可执行工具。
- [AgentDojo](https://arxiv.org/abs/2406.13352)：论文包含 97 个任务和 629 个安全测试用例，并报告模型即使无攻击也会在部分任务失败，攻击会破坏部分安全属性。该环境用于系统化评测，不替代目标工具、数据和副作用上的回归测试。
