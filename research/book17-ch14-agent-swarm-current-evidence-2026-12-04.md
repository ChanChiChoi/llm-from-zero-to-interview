# 第 17 册第 14 章：Agent Swarm 资料核验

记录日期：2026-12-04。本文仅记录本章联网核验的来源、事实口径和未验证边界；正文修改与静态验收记录在 `progress/`。

## 来源与阅读记录

### 1. Anthropic：Building effective agents

- 来源：[Anthropic Research](https://www.anthropic.com/research/building-effective-agents)，官方工程文章；2026-12-04 复核。
- 类型与证据：厂商工程设计文章，支持其对顺序、并行、路由和 evaluator-optimizer workflow 的设计建议；不是受控的跨架构性能比较。
- 来源支持：文章把“拆成可独立处理的子任务并行执行”列为一种 workflow 模式，并建议只有任务子步骤可并行或需要多视角时才考虑并行。
- 边界：这是公开工程经验，不能证明增加 Agent 数量会普遍提升质量或降低成本。

### 2. Moonshot：Kimi K2.6 发布材料与当前 Agent Swarm 帮助说明

- 来源：[Kimi K2.6 官方博客](https://www.kimi.com/en/blog/kimi-k2-6)、[Kimi Agent Swarm 帮助中心](https://www.kimi.com/en/help/agent/agent-swarm)；2026-12-04 阅读。
- 类型与证据：发布方产品材料和帮助中心说明，支持发布方披露的案例、产品接口说法和核验日可见版本；不构成独立 benchmark。
- 来源支持：K2.6 博客标记发布日 2026-04-20，描述最多 300 个 sub-agent 和 4,000 个 coordinated steps；该博客还报告在 Qwen3.5-0.8B 本地推理优化案例中超过 4,000 次 tool calls、超过 12 小时，以及 `exchange-core` 案例超过 1,000 次 tool calls、约 13 小时。帮助中心当前仍回顾 K2.6 的 300 sub-agent / 4,000 tool call / 4.5 倍并行加速说法，同时称当前 Agent Swarm 由 Kimi K3（K3 Swarm）驱动。
- 边界：coordinated steps、tool call、运行时长和并发 sub-agent 数是不同指标；官方材料没有证明两项长时程案例均使用 300 个 Agent，也没有给出独立、同条件的并行吞吐实验。K2.6 数字不能写成当前 K3 Swarm 配置。

### 3. Moonshot K2.6 模型卡与配置

- 来源：[Kimi K2.6 模型卡](https://huggingface.co/moonshotai/Kimi-K2.6)、[配置仓库当前文件](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/config.json)，另参考固定快照 `7eb5002f6aadc958aed6a9177b7ed26bb94011bb`；2026-12-04 阅读。
- 类型与证据：模型发布方账号维护的模型卡和配置；可支持公开接口说明及配置字段，不证明外部 harness 的实际路由效果。
- 来源支持：配置记录 384 个 routed experts、每 token 使用 8 个 expert、1 个 shared expert；模型卡说明 `preserve_thinking` 默认关闭，可将 `reasoning_content` 保留到后续轮次。
- 边界：MoE expert 是模型内部结构，sub-agent 是运行时/harness 中的执行实例，二者不是一个数量单位。模型卡的 preserve-thinking 语义不代表工具调用、权限决定或外部副作用能从该字段单独重放。

### 4. SpaceXSI / Grok：Realtime Multi-agent Research

- 来源：[Grok Multi-agent 文档](https://docs.grok.com/developers/model-capabilities/text/multi-agent)、[Grok 4.20 beta 模型页](https://docs.grok.com/developers/models/grok-4.20-multi-agent-beta-0309)；2026-12-04 阅读。
- 类型与证据：服务方动态 API 文档，支持核验日展示的 model alias、beta 版本、参数和输出合同；不支持一般性能、SLO 或安全保证。
- 来源支持：文档列出 alias `grok-4.20-multi-agent`、4/16 两种 Agent 规模以及 `reasoning.effort` 的对应值；说明 leader 汇总多 Agent 结果，默认返回工具调用和 leader final response，设置 `use_encrypted_content` 后才在响应中包含加密的 sub-agent 状态。模型页显示版本 `grok-4.20-multi-agent-0309`。
- 边界：`reasoning.effort` 在该模型上用于选择 Agent 数量，不是普通单模型推理深度。内置 server-side tool 的执行不等于宿主 function call 的授权；工具、来源和 agent trace 的可见性受服务端输出合同限制。beta model ID、别名、参数和价格可能变化，复现需另行固定文档版本与模型版本。

## 未验证边界

- 未独立运行 Kimi 或 Grok 产品、评测其 Agent 数、吞吐、价格或长任务结果。
- 未运行本章 Python demo；发布方案例和产品文档不能替代目标系统的同条件消融、成本测量、外部 verifier 与故障恢复测试。
- 工程评估应固定任务集、模型 revision、worker 数、工具、观察/权限、总预算、时限、验证器和环境版本，并同时报告质量、成本、延迟和副作用。
