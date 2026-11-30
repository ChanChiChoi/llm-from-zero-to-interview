# Agent Prompt Injection：Harness 与动作判定核验（2026-11-30）

## 研究问题与范围

为 Agent 间接提示注入评测核对三件事：攻击载荷是否实际到达模型；攻击结果是否按参数、目标与外部状态判定；测试是否区分防御拒绝与 Agent/环境缺少工具能力。检索日期为 2026-11-30，使用英文检索词 `agent prompt injection benchmark harness payload delivery tool arguments audit trail`、`OWASP LLM01 2026 prompt injection` 和 `OpenAI agent builder safety untrusted data`，优先核对官方文档与论文原文。

## 研究发现

### 评测 harness 可能产生可信但错误的安全率

- **来源：** Animesh Shaw，*Silent Failures in Agentic Security Evaluation: A Validated Harness for Tool-Call Mediation Under Indirect Prompt Injection*，[arXiv 摘要页](https://arxiv.org/abs/2609.32691)，2026-09-26 提交的预印本。阅读摘要、缺陷分类和结果说明。
- **来源支持：** 作者审计一个 IPI benchmark/harness，列出四类可能扭曲结果的缺陷：payload 没有送达预期输入位置；评分只看工具身份、不检查调用参数；把工具能力不足混成成功防御；没有保存可追溯轨迹。作者在同一组轨迹上比较原有与修订定义，报告某一身份级评分为 21.7% 攻击成功、参数级复核为 1.2%；该结果说明评分契约会改变报告值。
- **证据等级：** source-backed（arXiv 预印本，非本项目复现）。
- **边界：** 具体差异来自作者审计的 benchmark、执行轨迹和评分定义，不是所有 benchmark 的通用修正系数，也不能据此断言其他研究无效。工程上可把四类缺陷转成 harness 检查项：确认载荷投递、按参数/资源/状态定义坏动作、运行配对良性工具任务、持久化完整 trace。

### OWASP LLM01:2026：注入面扩展到工具输出和持久记忆

- **来源：** [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，访问于 2026-11-30；核对风险定义、输入面、影响和防御描述。
- **来源支持：** 官方风险条目把直接用户输入、检索内容、工具输出、多模态输入、推理中间内容和持久记忆纳入风险定义；指出当前模型对指令和数据没有架构级分隔，因此防御需要落实到应用架构和动作路径。
- **证据等级：** source-backed（OWASP GenAI Security Project 风险分类与建议）。
- **边界：** 风险分类和缓解建议不代表模型成功率、生产事件率或具体部署的安全保证。

### OpenAI Agent 安全指南：让外部数据先经过受约束的提取

- **来源：** [Safety in building agents](https://developers.openai.com/api/docs/guides/agent-builder-safety)，访问于 2026-11-30；阅读 prompt injection 定义和组合防护建议。
- **来源支持：** 官方开发指南建议不要让不可信数据直接驱动 Agent 行为；可从外部输入提取有限、结构化字段（例如 enum 或经验证 JSON），并在关键步骤组合 guardrail、用户确认和其他控制。
- **证据等级：** source-backed（官方实现指南）。
- **边界：** 这是实现建议，不是独立实验或安全效果比较。具体 schema、权限决策和确认机制仍应按应用服务端定义并测试。

