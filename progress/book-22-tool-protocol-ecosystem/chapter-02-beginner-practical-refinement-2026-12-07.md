# 第二十二册第二章精修记录：工具调用往返与结果关联

日期：2026-12-07

范围：整章复读，并在原章节文件中重写 2.3–2.4 的关键解释；保留目录、标题层级和章节中心思想。本轮按用户要求不读取旧 `progress/` 记录。

## 诊断与重写决定

原稿对四家 API 的调用标识和结果字段已有准确对照，也明确客户端工具由应用执行。主要理解断点是读者先看到若干字段名，却没有一条有具体值的往返轨迹，容易记住字段而不能说明哪个组件何时使用它；Responses 输出项 `id` 与结果关联用 `call_id` 的区别也较抽象。错误工具结果及模型可能再次提出调用的关系需要更具体。

采用主题思想不变重写：以一笔虚构订单查询串起模型请求、应用检查与执行、结果关联；再把各 API 的字段映射回同一责任链。补充手动续接 Responses 历史的边界，并以 Anthropic `is_error` 展示失败结果和应用循环上限的关系。保留供应商字段对照表作为查询入口，不改变 02a 的 2.1–2.5 中心思想或把本章扩成通用调度/执行章节。

## 研究依据

本轮核对 OpenAI Function Calling、Chat Completions 与 Responses API 参考、Responses 对话状态文档；Anthropic Messages 工具调用合同；Gemini Interactions 函数调用示例。University of Maryland CMSC389A Fall 2026 工具使用课程用于确认“请求—应用执行—结果回传—继续生成”的教学轨迹。证据链接及适用范围记录于 `research/book-22-tool-protocol-ecosystem/tool-call-roundtrip-and-result-correlation-practical-evidence-2026-12-07.md`。

本轮未找到具备可复现条件和结果数据的跨供应商调用 ID 生产案例，因此没有增加延迟、可靠性或成功率收益主张。生产层并发、重试、恢复与权限体系仍按本册及相关书册的后续章节处理。

## 修改和验收

- 2.3 增加虚构订单 `A204` 的请求—执行—回填轨迹，解释 `call_id` 关联、输出项 `id` 区别和应用侧参数/权限检查。
- 2.4 补充手动维护 OpenAI Responses `input` 时续接 `response.output` 的要求；保留 Anthropic 与 Gemini 各自的消息容器和历史管理说明。
- 2.4 补充 Anthropic 失败结果 `is_error` 的特定合同示例，并明确是否重试及循环预算由应用控制。
- 按本章范围复核标题层级、链接、表格、Markdown 围栏及空白；运行 `git diff --check`。未新增公式或可执行代码，因此无需公式渲染或代码运行验收。

## 待维护

供应商 API 文档持续更新。未来涉及字段/状态方式时，应按端点重新核对版本；本次静态检查不代表目标平台公式渲染或 PDF 构建验收。
