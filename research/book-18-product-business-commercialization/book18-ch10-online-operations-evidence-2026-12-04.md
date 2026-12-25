# 第十八册第十章：上线运营与反馈闭环资料复核（2026-12-04）

## 研究范围

核对本章关于 OpenAI Evals 平台关停和迁移建议的时效性。此记录只保存新核实的资料事实和边界，不将平台变更推广成通用评估方法结论。

## 来源、核实内容与边界

| 来源 | 本轮核实内容 | 证据边界 |
| --- | --- | --- |
| [OpenAI API 弃用记录](https://developers.openai.com/api/docs/deprecations) | 页面将 Evals API 和 dashboard、datasets、prompt optimizer 及 eval 工作流相关 graders 列为 2026-11-30 关闭；页面同时列出其他独立功能的弃用时间。 | 只支持 OpenAI 对其 API/平台功能的生命周期公告；不能据此推断其他供应商工具或团队自建评估流程停止。 |
| [OpenAI Migrate from Evals](https://developers.openai.com/api/docs/guides/evals) | 截至核对日，迁移指南建议找回已有输入样本、提示词、grader 定义和结果；先重建少量案例、核对断言与输出，再扩展完整数据集或 CI 流程，并给出 Promptfoo 作为迁移工具入口。 | 是 OpenAI 当前的迁移说明及其工具建议；工程团队仍需验证任务样本、判分规则、数据处理、版本与 CI 是否符合自己的要求。 |

## 未覆盖边界

- 本轮没有比较第三方评估工具，也没有验证任一团队的实际迁移项目。
- 平台页面可能继续变化；生产迁移时应重新检查官方弃用页、迁移指南与项目现状。
