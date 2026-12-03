# 第十二册第十章：系统设计面试正文研究证据

检索与核对日期：2026-12-01；时效性页面复核：2026-12-02。

## 研究范围

核对本章涉及的 Agent runtime 责任边界、Agent 评估流程、评估产品生命周期、生成式 AI trace 内容采集和 LLM judge rubric 风险。正文中的负载、延迟、token、成本和错误计数是教学假设，不是线上观测；章节用它们演示如何复算和限定结论。

## 来源与发现

### Agent runtime 与评估

- **OpenAI API: Agents**：<https://developers.openai.com/api/docs/guides/agents>。访问日期：2026-12-02。官方比较 Agents API、Agents SDK 与 Responses API 的状态所有权、工具执行和运行环境；文档说明 Agents SDK 运行在应用内，由其 runner 管理 Agent 循环和 handoff，应用仍负责部署、存储、审批和 runtime 集成。该页支持接口责任边界的产品示例，不证明其他框架有相同分工。
- **OpenAI API: Running agents**：<https://developers.openai.com/api/docs/guides/agents/running-agents>。访问日期：2026-12-02。说明 SDK runner 在模型输出后可执行工具、切换 handoff agent 或返回最终结果，并给出历史状态可存于应用、SDK session、Conversations 或 response chaining 等策略。它支持区分“Agent 循环由谁负责”和“跨轮状态放在哪里”；选择仍取决于应用的部署、存储和治理约束。
- **OpenAI API: Evaluate agent workflows**：<https://developers.openai.com/api/docs/guides/agent-evals>。访问日期：2026-12-02。官方建议使用 trace 定位单次运行偏离预期的位置，把真实失败转为可重复测试；测试既检查最终回答，也检查工具调用、参数和 handoff 等关键中间行为，并对变更前后的同一组样本回归。它支持将中间动作纳入评估这一设计示例，不证明某一个 eval 产品或 API 是通用要求。

### Evals 产品生命周期

- **OpenAI API: Deprecations**：<https://developers.openai.com/api/docs/deprecations/>。访问日期：2026-12-02，查阅 past deprecations 表。该表将 Evals API、dashboard、Datasets、prompt optimizer 和评估工作流 graders 的停用日期列为 2026-11-30，并将 Promptfoo 与 fine-tuning 时间线列为后续入口。
- **OpenAI API: Migrate from OpenAI Evals**：<https://developers.openai.com/api/docs/guides/evals>。访问日期：2026-12-02。迁移页说明 Evals API 和 dashboard 已于 2026-11-30 关闭，并给出用 Promptfoo 重建评估的操作路径。此处只支持本书所述厂商产品的当期生命周期；不支持“评估平台”这一系统类型已经过时的结论。

### Trace 内容与隐私

- **OpenTelemetry GenAI semantic conventions: GenAI spans**：<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md>。访问日期：2026-12-02，查阅 “Full (buffered) content” 与 content capture configuration。约定将系统指令、用户消息和模型输出视作可能敏感且体积较大的内容，建议 instrumentation 默认不采集，并允许使用者显式启用；也描述将内容保存在外部存储并在 span 中引用的模式。它是随仓库演进的语义约定，给 instrumentation 提供建议，不替应用、SDK 或 telemetry backend 实施授权和保留策略。

### LLM judge 的 rubric 风险

- **Judging LLM-as-a-Judge: Concerning Rubric Artifacts in LLM-based Evaluations**：<https://openreview.net/pdf?id=3264c6b5e0ec76de2b86b32d45687945ad6eaa3b>。访问日期：2026-12-01，阅读方法和实验设置部分。论文以 HealthBench 及其变体为测试对象，训练只读取 rubric 文本、不读取候选回答和上下文的 probe 来预测 LLM judge 标签；报告在其相应设置下高于随机水平的可预测信号。它提示要检查 rubric 是否含有与标签相关、却不依赖候选回答质量的线索；结果限于论文的医疗问答数据、模型、标注和实验设置，不能外推为其他领域或所有 judge 的可靠性结论。

## 正文证据边界

容量、成本、延迟和评估数字均标作教学输入。真实系统的部署判断要使用带版本、工作负载、硬件、分母和服务目标的 trace、实测及回归结果。RRF、Little 定律、KV 缓存估算、SRE 重试预算和 NIST 风险管理等原有来源仍只支持本章各自声明的范围；本记录中的 OpenAI 与 OpenTelemetry 来源不替代它们。
