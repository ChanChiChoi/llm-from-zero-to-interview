# 第十九册第一章：排障证据链当前资料复核（2026-12-04）

## 研究范围

复核本章关于 Agent tracing、trace grading、OpenTelemetry GenAI 内容采集和 NIST AI RMF 版本状态的外部事实。来源只支持其公开说明的接口、语义约定或框架状态，不替代目标项目的配置验证。

## 来源、核实内容与边界

| 来源 | 本轮核实内容 | 证据边界 |
| --- | --- | --- |
| [OpenAI Agent workflow evaluation](https://developers.openai.com/api/docs/guides/agent-evals)、[Tracing](https://developers.openai.com/api/docs/guides/agents-api/tracing) | 当前指南仍支持用运行 trace 查看模型步骤、工具调用、安全护栏及移交，并建议把发现的失败转成可重复测试。 | 这是指定 OpenAI API/SDK 的指南；SDK 配置、项目日志和业务任务结果仍需在目标环境中验证。 |
| [OpenAI trace grading](https://developers.openai.com/api/docs/guides/trace-grading)、[Evals migration](https://developers.openai.com/api/docs/guides/evals)、[deprecations](https://developers.openai.com/api/docs/deprecations) | Evals API/dashboard 及相关数据集、提示优化器和 grader 工作流于 2026-11-30 关闭；Agent trace 仍可查看，而 dashboard 的 trace grading 流程不再可用；迁移指南建议用 Promptfoo 重建可重复测试。 | 只支持 OpenAI 所列功能的生命周期状态及其迁移建议；不代表 trace 方法、其他平台或组织自建的评估工作流停止。 |
| [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md) | 当前约定将 instructions、inputs、outputs、工具定义等视为可能敏感或体量较大的内容；内容采集默认关闭，需要显式 opt-in，并建议生产环境可将内容置于独立受控存储、span 记录引用。 | 语义约定状态为 development；它不规定应用的权限、脱敏、保留、删除策略，也不能证明具体 SDK 已按配置执行。 |
| [NIST AI RMF 页面](https://www.nist.gov/itl/ai-risk-management-framework) | NIST 当前说明 AI RMF 1.0 正在修订，这是 White House AI Action Plan 指定的更新工作；框架定位仍为自愿使用。 | 只支持页面所示的框架状态和自愿属性；不构成法规要求、认证或项目合规结论。 |

## 未覆盖边界

- 本轮未在实际 Agents SDK、OpenTelemetry SDK 或生产后端验证 trace 导出与内容采集设置。
- 供应商与标准页面会继续变化；部署、事故排查或合规决策时应重新核对有效版本和本地配置。
