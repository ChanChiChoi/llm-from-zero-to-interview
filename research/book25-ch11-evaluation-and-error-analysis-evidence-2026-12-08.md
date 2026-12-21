# 第25册第十一章：SFT 评估与错误分析证据

## 研究问题与范围

- **研究问题：** 从 Base 到 SFT/PEFT 的固定任务输出，如何建立可复核的离线比较、错误切片和后续回归集边界？
- **对象：** 当前多轮客服流程建议项目可运行的 `raw_action_event` 分支。该分支以“下一条 benchmark 行已知是 action event”为条件，预测 ABCD 记录里的 action name；不将其视作已批准客服建议、真实任务完成或安全评估。
- **检索时间：** 2026-12-08。
- **检索方式：** Web 搜索及原页面阅读；英文检索词包括 `agent evaluation graders capability regression evaluation set`、`generative task custom metrics evaluation harness`、`customer support multi-turn eval outcome rubric`；分别检查 Anthropic 工程实践文章、EleutherAI 官方评估框架文档和固定项目评测代码。
- **证据类型：** 官方工程实践文章、开源评估 harness 文档、仓库固定版本实现。搜索和文档说明方法设计，不代表本项目实验已经执行。

## 主要发现

### 评估任务、输出、grader 与 outcome 应分清

Anthropic Engineering 文章将 eval 描述为输入 AI 系统并使用评分逻辑衡量结果；文章把 task、trial、grader、transcript、outcome 与 evaluation harness 分开定义。它特别指出多轮 agent 会修改环境状态、错误可在轮次中传播，最终措辞与环境中的最终状态也可能不同。对客服系统的说明建议结合可验证的最终状态和 rubric，但这是对具备工具/状态交互的 conversational agents 的工程实践，不意味着本项目目前的条件式 action-name 目标已覆盖 end-to-end 结果。

- 来源：[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，Anthropic Engineering，Published Jan 9, 2026；结构与 agent 类型见页面“Structure of an evaluation”及“Evaluating conversational agents”。
- 页面支持：评估时区分输入、评分逻辑、grader、交互轨迹与最终状态；多轮客服工作流需要超出单次字符串的检查。
- 不支持：本项目的已获批业务状态合同、真实客服通过率或模型表现；示例不提供普遍适用的本地指标阈值。

### 代码 grader、model grader 和人工 grader 各有边界

该文章列出 code-based、model-based 和 human graders。确定性检查速度快且易复现，但对合法输出变化可能较脆；LLM grader 更灵活但存在非确定性、成本与校准需求；人评可处理歧义但耗时。它建议尽量用可确定性检查的维度，并在需要主观判断时用清楚的 rubric 和人工校准。其模型/人工评估是实践建议，不能替代本项目的标签审核。

- 来源：同上，页面“How to evaluate AI agents / Types of graders for agents”。
- 本地映射：raw-event 当前 JSON 结构和 action label 可以程序化核验；知识、角色、偏好和安全问题需要各自审核过的规则/rubric，不能套用 raw-event parser。

### Capability 与 regression 是不同用途的评估集

Anthropic 文章区分能力/质量评估与回归评估：前者找出尚未掌握、可供提升的任务；后者保护以前已经能做对的行为，修订后检查是否退化。文章称能力集可从较低成功率开始、回归集通常希望接近全通过，并可把成熟的能力集转成回归用例。这是特定团队的实践描述，不是本书项目的统计门槛。该区分支持将开发集、待挑战能力集与确认行为的回归集分开管理。

- 来源：同上，“Capability vs. regression evals”。
- 边界：本项目 ABCD dev 已参与开发，不是盲测；pending 合成样本尚无审核通过的 gold/family split，暂不能作为任何评估集计分。

### 多维评分要依照任务，生成任务可使用自定义指标

EleutherAI 的 `lm-evaluation-harness` new-task 文档把任务定义、生成输入与目标、generation kwargs 和 metric list 分开，说明简单生成任务可以检查参考字符串 exact match；若不合适，应为任务记录自定义 scoring metric。任务配置和代码版本可共同复用，提升评估合同的可分享性。

- 来源：[New Task Guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md)，EleutherAI/lm-evaluation-harness 官方文档；页面说明适用 lm-eval `v0.4.0` 起，但仓库主分支持续更新；检索日期 2026-12-08。
- 具体阅读：“Creating a YAML file”“Selecting and configuring a dataset”“Setting metrics”。
- 支持：自定义任务可以定义 prompt/target 处理和非 exact-match metric；不要求所有生成任务只用一种通用分数。
- 不支持：本地项目必须采用该 harness，也不说明该框架自动处理本地 source lineage 或当前模型兼容性。

## 本项目映射与证据边界

- 当前训练脚本已生成逐样本 `sample_id`、gold/predicted action、JSON validity 和 exact-match 记录；已有 report 包含数据 hash、模型 revision、dev token/截断统计、最大生成 token、设备与资源等信息。SFT 导出 lineage 包含源 sample、split、对话和轮次；本轮扩充 sidecar 的可观测切片 metadata 为上下文轮数、此前客户轮数和最近发言角色。
- 新增 `analyze_sft_errors.py` 只消费完整 dev 预测、run reports 与 SFT manifest；校验输入合同后计算 valid-JSON rate、exact match、macro-F1、per-label support、confusion、上下文切片和逐样本配对变化。预测 sidecar 新增每条 dev 样本在该 tokenizer 与 max-sequence 配置下是否发生截断的标志，供截断分组使用。输出错误队列只写 sample ID、标签与上下文 metadata，不存原文。
- 输出分组可以定位“错误聚在何处”，不自动推断训练、数据、策略或评估器的根因。多个行可能来自同一对话，报告记录去标识化的对话 cluster 数量；未做对话族 bootstrap、置信区间或统计显著性检验，指标差异是本 dev 上的描述性结果。
- `raw_action_event` 的所有指标只衡量条件式 benchmark 标签复现。获批菜单建议、端到端流程状态、知识使用、persona、一致性、安全、过拒绝、通用能力和真实用户结果都需要独立的目标合同、样本资格、grader 与评估路径。
- 第十一章暂用自研 Python 标准库分析器，不引入 `lm-evaluation-harness` 依赖。这是根据当前数据保存在本机且需要检查训练 lineage 和跨 report sample pairing 作出的项目设计选择；若后续添加标准 benchmark、多种推理后端或复杂任务 grader，可再评估通用 harness。

## 检索未覆盖与待核问题

- 尚未确定 3,684 行 dev 的最终评估效能、类别置信度区间或对话级不确定性；需先收到用户目标容器的 Base/SFT/LoRA/QLoRA/IA3 完整 dev reports 与预测。
- 尚未核对目标容器实际报告是否全部包含相同 `input_manifest_sha256`、dev data/lineage hash、max sequence、完整 dev policy 和 predictions hash；本地脚本需等待用户执行。
- 010–018 knowledge/persona/safety sample 与 001–009 workflow sample 仍待审核，政策轨和 reference 未冻结；因此无法从当前研究记录推断其适合何种自动评分/人工rubric。
