# 第二十二册第七章精修记录：工具调用失败恢复与人工交接

日期：2026-12-07

范围：按本册目录和章节设计审阅《工具调用失败恢复与人工交接》，保留 7.1–7.5 中心和结构。本轮没有读取旧 `progress/` 记录。

## 诊断与讲解决定

原稿已按调用链区分模型、参数、业务、权限、API 与外部服务故障，并用“超时不等于副作用没发生”建立关键工程直觉。它已经明显比抽象的重试原则实用。本轮重点检查动态源和让“状态未知”这一原则更方便读者执行。

在 7.3 增加会议室预约连接超时的逐步处置：事先记录一次用户操作标识，只有服务合同支持时才以同一幂等键重放，先查询权威状态；无法确认是否已执行则暂停自动重试并交接。这个例子避免初学者把模型重提相同调用误当成安全的业务重放。另将 IETF Idempotency-Key 草案状态日期更新到 2026-12-07。

## 研究依据

核对 OpenAI Error codes / Rate limits / SDK retry behavior，Anthropic `tool_result.is_error`，Gemini Interaction 与 `function_result` 的错误区分，RFC 9110 幂等和 RFC 6585 429，AWS 的退避与幂等实践，以及 IETF draft-09 当前状态。人工审批示例核对 OpenAI Agents SDK 文档。来源证据和适用边界见 `research/book-22-tool-protocol-ecosystem/tool-failure-recovery-retries-human-handoff-2026-12-07.md`。

## 修改内容

- 保留原有错误分层、API 错误与工具结果错误区分、限流与额度区分、降级条件及执行前确认/执行后接管。
- 在 7.3 增加一个可操作的超时恢复步骤，强调未知状态不可报告为成功，不可盲目新建一次预订。
- 更新 Idempotency-Key 草案状态日期，并保持其“仍是 Internet-Draft，不是 RFC”的边界。

## 验收

- 7.1–7.5 标题顺序保留；Markdown 围栏成对；章节内引用均为明确网页链接。
- `git diff --check` 通过。没有构建 PDF，也没有运行自动化测试或目标平台渲染。
