# 第二十二册第十四章精修记录：工具调用追踪与审计

日期：2026-12-07

范围：按当前 02a 契约审视 14.1–14.5，并对原正文作中心不变精修。本轮按有效目录顺序处理，不用既有 progress 记录判断是否跳章。

## 诊断与讲解路径

原稿已具备订单查询案例、标识对照表，以及遥测、审计和重放的区分；其中 `Span ID` 所在行把“标识当前步骤”与“指出上游因果步骤”写在一起，初学者可能误以为 Span ID 本身记录了父子关系。现有跨层 ID 案例也没有直接示范排障者应按什么顺序从业务任务追到 provider 调用、工具执行和结果回填。

按 02 锚点将 trace 解释为一次请求的全程记录、span 解释为其中一步，明确 `Parent Span ID` 指向直接上游；沿 `task-57` → `call-92` → `exec-203` 增加一次简短的“查询无结果”排查顺序，并提醒 trace 缺失不能当作未执行的证据。复核 OTel GenAI Execute Tool convention 后，将状态核验日期更新为本轮日期，并按字段是否由 provider 提供说明 call ID 的记录边界。

## 研究依据

核对 OpenTelemetry trace data model、sampling 与 GenAI Execute Tool convention，W3C Trace Context、OWASP Logging Cheat Sheet、OpenAI Evaluate agent workflows，以及 UC Berkeley 分布式系统 record/replay 技术报告。来源与适用边界记录于 `research/book-22-tool-protocol-ecosystem/tool-call-tracing-audit-privacy-and-evaluation-2026-12-07.md`。

## 修改内容

- 14.1 用一次请求的全程/步骤解释 Trace ID、Span ID 和 Parent Span ID，修正父子操作的标识归属，并加入从 Task ID 逐步追到结果回填的排查路径。
- 14.2 将 GenAI convention 的核验日期更新到 2026-12-07，并说明 provider call ID 只有在上游提供时才可记录。
- 保持 14.1–14.5 的现行标题和职责；核心案例与 trace、audit、replay、eval 之间的边界均符合当前大纲。

## 验收

正文标题层级与 02a 的 14.1–14.5 一致；本章与新增研究记录中的链接、围栏和空白已作静态检查；一手规范、官方文档及论文/技术报告已在线核对；`git diff --check` 无输出。未运行自动化测试或 PDF 构建；本轮未修改公式或代码。
