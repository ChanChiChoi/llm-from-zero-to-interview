# 第七册第十二章：评估体系工程落地证据

核验日期：2026-11-26。研究主题是把应用级评估从任务目标连到数据、执行、评分、分析、发布门禁和线上回流；读者是具备本册声明前置、需要理解企业评估项目的初学者。资料用于正文事实核验和教学组织，不能证明某平台适用于所有团队。

## 工程实践与讲解组织

### Anthropic：Demystifying evals for AI agents

- 来源：[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，Anthropic Research，页面核验于 2026-11-26。
- 实际阅读：研究 Agent、computer-use Agent、随机性和从零建立评估的相关章节，特别是任务来源、任务明确度、正反例覆盖、环境隔离、grader 选择、阅读 transcript 和长期维护。
- 来源支持：作者建议从手工测试、用户反馈、bug tracker 和支持请求形成初始任务；早期小幅 suite 可从约 20–50 个真实失败任务开始，但文章把它限定为早期快速启动经验，成熟系统和小效果检测需要更多、更难的任务。任务应可由正确执行的 Agent 通过，grader 应与任务定义相符；可确定的检查优先使用程序，开放式部分可用经人工校准的 LLM grader；应检查运行 transcript，区分 Agent 真实失败与题目、环境或评分器错误。运行 Agent 时需考虑跨试次残留状态、随机性和任务目标所需的 pass@k / pass^k。
- 边界：这是 Anthropic 面向自身产品与研究团队的实践指南，所举产品、数字和建议不是行业标准。20–50 不是通用样本量或显著性保证；文章中关于内部模型和工具的观察不能外推到任意 Agent。关注最终交付物而非固定工具顺序只适用于多个执行路径都有效的任务；权限、安全和必须遵守的契约仍需检查轨迹与副作用。

### OpenAI Cookbook：收据审核评估驱动系统设计

- 来源：[Eval-Driven System Design: From Prototype to Production](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection)，OpenAI Cookbook，页面核验于 2026-11-26。
- 实际阅读：问题定义、项目生命周期、组装样例、端到端 V0、专家标注、业务指标映射、多步任务的阶段评分和 grader 部分。
- 来源支持：案例从业务用户当前怎样审核收据开始；在标注数据不齐全时先构造端到端 V0，再请领域专家纠正模型输出并讨论判断规则；对多阶段流程分别评价抽取、依据给定字段作出审核判断和最终端到端决定；对业务价值同时计算自动化运行、人工复核、漏检损失和工程成本。
- 边界：该页面使用小规模教学案例和 OpenAI 平台工作流，不是生产效果对照实验。案例提供的是问题拆解和迭代样式，不证明其 grader、API 或经济计算可直接复制到知识助手。使用其数字、字段或接口时须按目标业务与产品文档重新核验。

## 官方平台与互操作文档

### MLflow GenAI Evaluation Datasets

- 来源：[Building MLflow evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/)，MLflow 当前 latest 文档，页面核验于 2026-11-26，未固定软件 release。
- 实际阅读：数据集用途、来源类型、trace 导入、期望值和 SQL backend 要求。
- 来源支持：评估数据可由既有 trace 或手工样例创建；可以附 inputs、expectations 和记录来源，用固定样本比较 prompt、模型和应用逻辑；当前文档说明 GenAI evaluation datasets 需要 SQL tracking backend，不支持 FileStore。
- 边界：这是不断更新的产品文档；对象接口和 backend 要求需按部署的确切 release 复核。平台可以记录来源，不能由此证明样本有代表性、标签正确或测量有效。

### MLflow Regression Testing and CI/CD

- 来源：[Regression Testing and CI/CD](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/)，MLflow 当前 latest 文档，页面核验于 2026-11-26。
- 实际阅读：数据集级评估与行为回归门禁的区别、trace 到失败样本再到 CI 测试的流程。
- 来源支持：文档将数据集评估定位为估计一组样本的聚合质量，将回归测试定位为检查已知失败行为是否重现；示例把普通 pytest 函数、scorer 和 MLflow run 记录连起来。
- 边界：示例证明该版本工具提供这种工作流，不证明固定案例能覆盖未知回归、LLM judge 的通过/失败结论正确，或 CI 内的单次运行足以代表随机系统的稳定成功率。

### OpenAI Evaluation Best Practices 与 datasets 指南

- 来源：[Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) 和 [Getting started with datasets](https://developers.openai.com/api/docs/guides/evaluation-getting-started)，OpenAI API 文档，页面核验于 2026-11-26。
- 实际阅读：定义目标、收集数据、选指标、运行比较；指标、人评与模型评判的适用面；dataset、prompt 版本、标注和 graders 的工作流。
- 来源支持：指南建议把目标、样本、指标和版本比较连起来；程序化指标、人工判断和 LLM grader 各有成本与盲点，自动 judge 应结合人工标注校准。
- 时效信息：OpenAI 当前弃用页把 Evals dashboard、API 和评估工作流 graders 的状态列为 Read-only，并将 2026-11-30 列为 shutdown date；datasets 指南写明既有内容自 2026-10-31 起转为只读。2026-11-26 核验时该日期仍是官方公布的关闭计划；未登录账户检查具体工作区状态。
- 边界：这是平台提供的建议和功能说明，不能证明其 judge 对任意任务有效。产品生命周期只适用于该平台；本章保留可迁移的数据、版本、样本证据和发布门禁原则，不能把旧 Evals UI/API 视为长期架构依赖。

### OpenTelemetry GenAI evaluation event

- 来源：[Semantic conventions for Generative AI events](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-events.md)，OpenTelemetry GenAI semantic conventions 仓库 main 分支，页面核验于 2026-11-26。
- 实际阅读：文档状态、事件捕获说明以及 gen_ai.evaluation.result 事件和属性。
- 来源支持：当前草案建议将评估结果事件关联到被评 GenAI span，或在无法获得 span ID 时用 response ID 关联；文档列出评价名称、标签/数值分数、错误类型和解释字段。
- 边界：仓库状态为 Development，文档注明事件和语言实现尚未普及。main 分支未固定 revision；字段可能变化。该约定只帮助遥测互操作，不定义任务正确性、金标、judge 效度、隐私策略或留存期限。

## 本章采用方式

正文使用企业知识助手 A/B 版本切换作为教学用合成案例，把用户目标、任务契约、样本、运行 attempt、trace、评分、分析报告和发布决定串成一条记录链。平台示例只展示当前官方材料中的对象和工作流，并在正文标明版本依赖与证据边界。合成阈值不作为行业门槛，Anthropic 的早期任务数量不作通用样本量建议，平台输出不被当作结论有效性的证明。

## 2026-11-27 补充核验：教学例子和工具状态

### HELM 论文中的覆盖率比较

- **来源：** Liang et al., [Holistic Evaluation of Language Models](https://arxiv.org/html/2211.09110)，论文正文，2026-11-27 访问。
- **来源支持：** 论文报告，在其核心场景中，既有工作对模型的平均场景覆盖为 17.9%；HELM 的标准化评测覆盖提高到 96.0%。
- **适用边界：** 这是论文所选模型与核心场景的覆盖比较，不是对所有语言模型评测的总体抽样，也不证明 HELM 的场景就代表某个企业产品任务。正文将其表述为该论文报告的共同场景覆盖改善。

### OpenAI Evals 与 Cookbook 示例状态

- **来源：** OpenAI [API 弃用说明](https://developers.openai.com/api/docs/deprecations)、[Datasets 指南](https://developers.openai.com/api/docs/guides/evaluation-getting-started)及[收据审核 Cookbook 案例](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection)，2026-11-27 访问。
- **来源支持：** 弃用页将 Evals dashboard、API 和评估工作流 graders 列为只读，并给出 2026-11-30 的计划关闭日期；datasets 指南称旧 Evals 内容从 2026-10-31 起只读。收据案例展示了拆分抽取、审核判断与端到端决定，并以专家更正输出建立 ground-truth 样本。
- **适用边界：** 时间表以公开文档为准，本轮未登录检查具体账户状态。收据案例中的 Evals API 应按旧工作流看待；可借鉴任务拆分与迭代方式，不应把 API/UI 示例视为新部署依赖。

### MLflow Regression Testing 与 OpenTelemetry GenAI evaluation event

- **来源：** MLflow [Regression Testing and CI/CD](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/)和 [Evaluation Datasets](https://mlflow.org/docs/latest/genai/datasets/)，以及 OpenTelemetry GenAI [evaluation event](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-events.md)，2026-11-27 访问。
- **来源支持：** MLflow 当前文档展示普通 pytest 测试与 scorer 的回归门禁，并区分评估数据集用于测量聚合表现、回归用例用于拦截已知失败。评估数据集要求 SQL tracking backend。OpenTelemetry 事件草案仍标记为 Development，并定义 `gen_ai.evaluation.result` 及其与被评操作的关联建议。
- **适用边界：** 这些是滚动更新的产品/规范文档，不锁定具体 release。工作流示例不证明测试集覆盖未知问题、评分器有效或数据代表目标用户；Development 规范的字段与实现情况可能继续变化。

### Anthropic Agent eval 起步建议

- **来源：** Anthropic Research，[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，2026-11-27 访问；页面标示发布于 2026-01-09。
- **来源支持：** 作者建议初期可从约 20–50 个由真实失败整理出的简单任务开始，并强调成熟 Agent 或较小效果检测需要更多、更难的任务。
- **适用边界：** 这是作者关于早期工程迭代的经验建议，不是正式统计功效计算、固定行业门槛或跨项目样本量保证。

## 2026-11-30 补充核验：托管 Evals 生命周期与对象链讲解

### OpenAI 托管 Evals 的当天状态

- **检索入口：** web 搜索 `OpenAI Evals API dashboard graders November 30 2026 status`；随后阅读 OpenAI [API deprecations](https://developers.openai.com/api/docs/deprecations) 中 Feature and endpoint deprecations 表（2026-11-30 访问）。
- **来源支持：** 表格仍将 Evals dashboard、API 和评估工作流 graders 标为 `Read-only`，Shutdown date 列为 Nov 30, 2026；替代项链接到迁移至 Promptfoo 的官方说明。
- **交叉核验：** OpenAI [Working with evals](https://developers.openai.com/api/docs/guides/evals)（2026-11-30 访问）称既有 eval 内容在 2026-10-31 转为只读，平台计划于 2026-11-30 关闭。
- **适用边界：** 公开文档给出官方生命周期公告，但并未证明本地账户或特定请求在当天的实际服务状态；本轮未登录账户或调用接口。Promptfoo 是供应方列出的迁移路径，不构成面向所有团队的独立选型结论。

### 同名开源仓库与托管服务的区别

- **来源：** OpenAI [openai/evals README](https://github.com/openai/evals)（GitHub main，2026-11-30 访问）及上述弃用页。
- **来源支持：** README 将 GitHub 项目描述为 LLM/LLM 系统评估框架和开源 benchmark registry，并提供本地安装/运行说明；弃用表指向的是 dashboard、API 和 graders。两者是不同交付对象。
- **适用边界：** README 页面并不能证明该仓库当前维护强度、适用性或每个依赖仍兼容；正文只说明不能把托管服务的生命周期公告直接推断到仓库代码，使用时仍须检查所选 revision。

### 贯穿对象链的讲解依据

- **来源：** Anthropic Research [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)（2026-11-30 访问；2026-01-09 发布），阅读 “The structure of an evaluation” 的 task、trial、grader、transcript/trace、outcome 和 harness 定义，以及 “Why build evaluations?” 的迭代背景。
- **来源支持：** 文章把任务定义为带输入与成功标准的测试，把一次 attempt 称为 trial，将 trace/transcript 解释为单次 trial 的完整记录，并把 outcome 与最终环境状态区分；它支持将样本、执行尝试、调用轨迹、评分和结果串起来解释。
- **适用边界：** 这是 Anthropic 对 Agent eval 的定义和团队经验，不证明所有平台必须采用相同字段名。正文只借鉴可追踪的一次执行链，不据此要求记录模型未公开的内部思维过程。

### 平台工作流和遥测状态复核

- **来源：** MLflow [Regression Testing and CI/CD](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/)、[Evaluation Datasets](https://mlflow.org/docs/latest/genai/datasets/)；OpenTelemetry GenAI [`gen_ai.evaluation.result`](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-events.md)，2026-11-30 访问。
- **来源支持：** MLflow 当前文档仍将数据集评估用于一组样本的聚合测量、回归测试用于已知失败的通过/失败门禁，并展示从 trace 选取样本、形成回归检查并纳入 CI 的流程；数据集功能当前要求 SQL tracking backend。OpenTelemetry 页面仍标为 Development，事件建议关联被评估的 GenAI span 或 response ID。
- **适用边界：** MLflow 为滚动更新的产品文档，接口和 backend 要求要按目标 release 复核；工作流不能证明代表性或 grader 有效。OpenTelemetry main 分支字段和实现成熟度可能变化，遥测关联不提供 ground truth、校准或隐私策略。
