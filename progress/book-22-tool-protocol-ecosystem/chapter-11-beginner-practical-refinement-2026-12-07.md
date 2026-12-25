# 第二十二册第十一章精修记录：工具调用合同与执行边界

日期：2026-12-07

范围：依照现行 02a 设计检查 11.1–11.5，并按主题思想不变方式精修原章节。没有依据历史 progress 记录决定跳过内容。

## 诊断与讲解路径

原稿的退款申请例子、接口到执行器的映射、client 与 hosted 工具区分，以及分层错误表已经贴近工程问题，中心和章节结构均可保留。11.4 从 HTTP 幂等定义及 AWS/IETF 资料切入，虽然术语准确，却没有让新手看见“退款服务已处理但响应超时”时究竟应先查什么、为何不能让模型直接再试一次；草案核验日期也落后于本轮。

按 02 的锚点指导，使用“创建一笔退款申请”的场景、超时后的逐步状态轨迹和标识对照表组合讲解。明确区分 Provider 调用关联 ID、业务请求/幂等标识和 Runtime 任务 ID；将标准与行业经验安排在执行过程之后，帮助读者看到结论从哪里来以及适用边界。

## 研究依据

本轮核对 OpenAI Function Calling 与 Using tools、Anthropic Tool reference/Handle tool calls、Gemini Function Calling、MCP 2026-07-28 Tools 规范、RFC 9110 §9.2.2、AWS Builders’ Library 和 IETF `Idempotency-Key` Datatracker 状态。证据与边界记录于 `research/book-22-tool-protocol-ecosystem/tool-call-contract-execution-and-idempotent-retry-2026-12-07.md`。

## 修改内容

- 11.4 改为从超时后可能“已创建但结果丢失”的退款申请走查安全判断：查询状态、重用同一业务标识重放、处理中等待，以及服务无保证时停止盲目重试。
- 补充同一调用 ID、业务请求标识、Runtime 任务 ID 分别解决什么问题，并说明相同参数不自动代表同一业务意图。
- 更新 IETF `Idempotency-Key` 状态核验日期至 2026-12-07，并保留其仍为草案、服务端支持及有效期需逐服务核对的边界。
- 其余各节维持既有退款案例、执行分工和错误分类；本轮未改变 02a 的标题与中心思想。

## 验收

验收通过：正文标题层级与 02a 的 11.1–11.5 一致；检查本章及新增记录中的 Markdown 链接语法与代码围栏，引用的一手资料均已在线核对；`git diff --check` 无输出。未构建 PDF，未运行自动化测试；本轮未修改公式或代码。
