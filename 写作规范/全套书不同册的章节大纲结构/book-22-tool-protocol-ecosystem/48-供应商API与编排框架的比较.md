# 第 48 章 供应商 API 与编排框架的比较

本章比较不同供应商和 Agent 框架怎样把工具调用能力暴露给应用，并将 API 字段差异与更高层的循环、状态管理和执行托管区分。重点是保留任务、工具、schema、结果关联、异步/并行和权限控制等共同问题，再标注每个产品当前实现；旧第 51 章 Programmatic Tool Calling 的供应商特定事实在此作为 OpenAI Responses/Agents API 实例，不将它作为通用协议独立主讲。

## 48.1 比较前固定模型、API 与执行路径

本节说明要记录 provider、模型版本、请求 API、SDK、可用工具类型、harness、执行归属、测量日期和实验条件。模型与接口行为会变化，同一 provider 的不同 API/模型也不必共享 schema 子集、工具格式或权限策略。

## 48.2 工具声明、参数约束与选择控制

本节比较各 API 的工具描述、schema 表达、strict/validated 模式、自动/强制/关闭选择以及工具搜索/延迟暴露。结构受约束生成能减少格式错误，但不替代业务语义校验和授权；只对官方公开的 schema 支持范围下结论。

## 48.3 调用与结果关联、并行和异步

本节比较 assistant tool-use block、function call item、call ID、结果回传、错误表达、并行开关、取消及异步返回机制。相同交互目标可能通过不同消息结构实现；产品字段和重试合同需查看当前文档，不能按 JSON 外观推断跨 API 互操作。

## 48.4 Client tools、Server tools 与托管能力

本节区分应用自己执行的 client-side function，与 provider/server 托管的浏览、检索、代码或远端 MCP 能力。执行主体决定数据边界、凭据责任、延迟、错误返回和审计可见性；“模型调用了 tool”本身不足以判断实际代码在哪里运行。

## 48.5 Framework/Harness 增加的运行循环

本节考察 Agent SDK/编排框架在原始 API 之上管理的工具注册、状态、路由、重试、审批、并行、子 Agent、持久化和 trace。框架便利性与可观察/可控程度需要按任务验证，不把高层 API 自动视为更可靠或更安全。

## 48.6 Programmatic Tool Calling 的供应商特例

本节限定介绍 OpenAI Responses API 与 Agents API 的 Programmatic Tool Calling：模型可生成 JavaScript 组合允许的工具，应用侧与托管 harness 的控制责任不同，V8 环境限制也属于产品行为。比较直接调用、适合确定性数据流的程序化步骤和需要新一轮模型判断的调用，不能将此功能称为 MCP/A2A 扩展或通用协议。

## 48.7 使用统一任务做对照与迁移判断

本节组织跨供应商对照时的共同任务、工具输入输出合同、同一成功标准和版本记录，并分开报告能力可用性、调用正确率、任务完成、延迟/成本与运维责任。接口迁移要检查 schema、结果关联、状态续接、凭据、审批和引用语义，而非只改客户端字段。

