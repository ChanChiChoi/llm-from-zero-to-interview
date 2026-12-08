# OpenAI Responses API 合同复核：2026-12-07

检索日期：2026-12-07。本记录补充并更新 2026-11-18/19 的 Responses API 合同证据，特别核对后台完成窗口、数据保留、状态与续接的变化。只依据 OpenAI 官方 API 文档；没有向 API 发请求，没有运行 SDK、示例或计费测试。

## 主题与当前证据

| 主题 | 当前官方文档支持的事实 | 边界 |
|---|---|---|
| 新旧接口与输出结构 | 迁移指南称 Chat Completions 仍受支持，并建议新项目使用 Responses。Responses 使用有类型的 Item；可以包含 message、function_call、function_call_output、reasoning 和多模态项。只取文字可用 SDK 的 output_text；涉及其他类型时按 item 处理。[Migrate to Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses) | 文档提到的性能或成本收益来自 OpenAI 内部评估，不作为本书的通用性能结论；迁移仍需在自己的任务上比较。 |
| Response 生成状态 | Create Response reference 当前列出 completed、failed、in_progress、cancelled、queued、incomplete。外层生成状态应和输出项、错误及 incomplete_details 一起判断。[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create) | API Response 结束不证明自定义函数已执行、外部副作用已提交或业务任务验收通过。 |
| 自定义函数与托管工具 | Function Calling 指南将函数定义为应用向模型开放的功能；模型提出自定义函数调用后，应用负责实际接入外部系统。Responses 通过 function_call 与关联 call_id 的 function_call_output 表示调用往返。Responses 也支持 OpenAI 托管工具，须遵循各工具自己的合同。[Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create) | JSON Schema 或结构化输出不代表权限授予，也不替代业务校验。并行执行策略属于宿主应用。 |
| 流式传输 | HTTP 流式通过 stream=true 使用 SSE 并发送有类型事件，包括 Response 生命周期、item 生命周期、文本 delta、函数参数 delta 等。[Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)、[Streaming event reference](https://developers.openai.com/api/reference/resources/responses/streaming-events) | delta 可能未完整，不能在参数拼好前执行；事件 sequence_number 不是应用副作用回执。 |
| 多轮上下文 | 当前指南列出手工传入历史、previous_response_id 与 Conversations API。previous_response_id 引用前序 Response；前序输入 token 仍计入用量。首轮 input 中的 developer message 会在链中保留，顶层 instructions 只作用于当前请求。Conversations 可跨会话、设备和工作保存对话项。[Conversation state](https://developers.openai.com/api/docs/guides/conversation-state) | 对话状态不是宿主任务 checkpoint、workspace 或外部系统事实；手工回放时须按模型/API 合同带回所需 item。 |
| Response 存储和数据控制 | store 默认 true；创建 Response 时设为 false 可关闭常规 Response application-state 存储；store=true 时文档写明至少存储 30 天，且有例外。滥用监测日志是另一类保留。API 数据默认不用于训练，除非客户明确同意。[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create)、[Data controls](https://developers.openai.com/api/docs/guides/your-data) | 组织资格、项目配置、端点、工具、图片/文件等可改变适用条件；不要仅凭 store 推断完整数据路径。 |
| Conversations 保留 | Data controls 表格将 /v1/conversations 与 /v1/conversations/items 列为保留到删除，当前不符合 Zero Data Retention 资格。[Data controls](https://developers.openai.com/api/docs/guides/your-data) | 这是文档列出的当前平台合同，不是部署用户的组织/合同审查。 |
| 后台暂存 | Background mode 即使 store=false 或启用 Zero Data Retention，也会为处理和取回结果暂存响应数据；文档称所有 completion windows 的临时请求内容均静态加密。Data controls 对默认 soonest 窗口列出约 10 分钟临时磁盘存储。[Background mode](https://developers.openai.com/api/docs/guides/background)、[Data controls](https://developers.openai.com/api/docs/guides/your-data) | 约 10 分钟只适用于文档点名的默认完成窗口；其他窗口、组织控制和工具须按当期页面查证。 |
| 后台完成窗口 | 当前参数为 background_options.completion_window，支持 soonest、2h、8h。2h 和 8h 需要 background=true、Standard processing，且 stream 省略或为 false；文档将其定义为被接受后在选择窗口内完成的目标。支持模型、处理资格、折扣和恢复条件会变化。[Background mode](https://developers.openai.com/api/docs/guides/background)、[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create) | 不在章节中硬编码模型名单或折扣价格，也不把完成窗口目标写成同步 SLA。 |
| 后台取消与流恢复 | 后台 Response 可以轮询或接收 webhook；cancel endpoint 只用于后台模式，重复取消幂等。后台流式只支持默认 soonest 并须在创建时开启，连接中断可用最后 sequence_number 作为 starting_after 继续读。[Background mode](https://developers.openai.com/api/docs/guides/background) | API 取消不回滚应用自定义函数造成的外部副作用；后台恢复约定不推广到普通同步 SSE。 |
| 用量与价格 | Response usage 提供模型输入/输出 token 细分；reference 另列可用时由托管工具上报的用量。价格须查看当前 Pricing 和实际账单。[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create)、[Pricing](https://developers.openai.com/api/docs/pricing) | Usage 不是应用自定义工具、重试、基础设施和人工处理的完整成本账单。 |

## 教学取材

章节以“登录后又跳回登录页”的代码修复任务贯穿一次请求，结合调用步骤表、输出项对照表、状态边界和迁移清单。章节把 API 名称和英文术语放在可观察的实际动作后面解释；目的在于让读者能追踪请求、工具执行和验收证据各在哪里。本说明记录编写选择，不声称这种组织方式对所有读者都产生固定效果。

## 未验证边界

- 未连接具体 OpenAI 组织、项目、模型或计费账户检查权限、区域和实际数据保留。
- 未运行 SDK/API 请求、工具执行或端到端迁移。
- 字段、模型、工具支持、完成窗口、保留策略和价格可更新；生产应用须复核部署日官方文档。
