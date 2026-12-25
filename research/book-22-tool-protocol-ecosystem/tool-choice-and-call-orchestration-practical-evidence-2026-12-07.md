# 工具选择与调用编排：API 合同与依赖关系证据

研究日期：2026-12-07

适用范围：第二十二册第四章。核对 OpenAI、Anthropic、Gemini 的工具选择和并行调用合同，并确认调用顺序应由数据依赖和业务要求决定。

## API 合同

| 接口 | 当前官方资料 | 可支持的结论及边界 |
| --- | --- | --- |
| OpenAI Function Calling | [Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling) | `auto` 可返回零个、一个或多个函数调用；`required` 至少调用一个；具名函数模式要求指定函数；`allowed_tools` 可限制候选。`parallel_tool_calls: false` 将一轮调用数限制为零或一个。并行是否可用还受模型支持范围影响。 |
| Anthropic Messages | [Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)、[Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use) | `auto` 让模型自行决定；`any` 要求调用一个提供的工具；`tool` 指定工具；`none` 禁止调用。某些模型/设置不支持强制模式，会报错。强制模式响应从工具调用开始，不先输出自然语言说明。API 不规定应用怎样执行多个调用，应用可并发、串行或混合；`disable_parallel_tool_use` 按所选模式限制调用数量。 |
| Gemini Function Calling | [Function calling 指南](https://aistudio.google.com/docs/function-calling) | `auto` 允许直接回答或调用；`any` 要求函数调用；`none` 禁止调用；`validated` 约束函数调用参数符合 schema。`allowed_tools` 可限制候选集合。官方文档说明声明会占用输入 token，候选规模扩大可能降低选择准确性，并建议在约 20–30 个工具时考虑按需检索；该规模建议仅属于 Gemini 文档，不应推广成跨模型阈值。 |

名称相近的调用模式不能只按字面推断等价语义。`validated` 是参数约束，不等价于必须调用；强制调用也不补足缺失输入、不授予业务权限、不保证工具成功。Anthropic 强制模式没有前置自然语言说明这一表现会影响界面设计；若产品要求调用前先告知用户，可用 `auto` 配合清楚的调用指令，并按目标模型验证表现。

## 顺序、并行与教学依据

| 证据 | 来源 | 可支持的结论及边界 |
| --- | --- | --- |
| 依赖图和并行波次 | [UMD Fall 2026：AI Agents—Planning and Execution](https://www.cs.umd.edu/class/fall2026/cmsc389A/Agents.html) | 教学材料将任务拆为带依赖的子任务，并按拓扑层次划分可并行波次；如果后续任务需要前序观察结果，就应等待。它用于解释概念，不是生产系统的性能测量。 |
| Planner/Executor 并行组织 | [LLMCompiler，ICML 2024](https://proceedings.mlr.press/v235/kim24y.html) | 论文介绍计划、任务获取与执行的组合，并在论文工作负载中研究并行。论文结果绑定其模型、任务、基线和评估设置，不能视为通用产品的延迟或成本保证。 |

退款示例中的“先查订单，再核验资格，最后提交申请”是把上述依赖原则应用到一个假设业务流程。具体退款规则、确认要求、是否需要重复确认、幂等和并发处理都由实际业务合同决定；本章不声称所有退款系统都采用相同流程。

## 未验证边界

本轮没有找到可复现的跨供应商生产对比，故不声称某种 tool choice 或并行策略普遍提升准确率、降低延迟或节省成本。工具数量建议、并行支持范围、模型设置和字段语义可能改变，集成时应重新核对目标 API 版本与模型文档。
