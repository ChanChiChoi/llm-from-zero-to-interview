# 第二十二册第 40 章：Skill 工作流与质量评估研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：从真实重复工作中提炼 Skill，检查触发、指引、脚本分工，并用基线、输出检查和执行记录迭代。
- 教学案例：每周把一版软件变更整理为面向用户的发布说明。
- 核对 Agent Skills 当前格式、创作者、描述和评估指南，Anthropic Agent eval 文档，以及 SkillsBench、SkillJuror 和 NVIDIA SkillEvaluator 项目资料。

## 已核实事实

### 1. Skill 应来自具体工作经验，且边界保持连贯

Agent Skills 创作者指南建议从实际执行任务和已有项目资料中提炼技能，记录可复用步骤、人的纠正、输入/输出格式、项目约定与失败处理；建议保留连贯的工作单元，避免覆盖太窄导致多个 Skill 必须同时加载，或范围太宽导致触发不准。它建议主文件保持适度细节，必要时将资料放在按需读取的参考文件中，并采用清楚的默认路线、程序步骤和验证环节。

来源：[Agent Skills best practices](https://agentskills.io/skill-creation/best-practices)、[Agent Skills specification](https://agentskills.io/specification)。

### 2. 描述字段只是在具体宿主中提供触发线索

Agent Skills 开放规范定义 `description` 长度和内容要求；创作者指南称描述是其所述触发流程中的主要候选选择线索，建议测试用户意图、不同说法以及近邻负例。开放格式并不规定所有宿主必须采用同一自动触发行为，因此正文要求在目标宿主实测 Skill 是否加载。

来源：[Agent Skills specification](https://agentskills.io/specification)、[Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions)。

### 3. 主文件建议长度是维护建议，非效果保证

当前 Agent Skills 规范建议 `SKILL.md` 主文件低于 5,000 tokens 和 500 行，并把详细资料放进 focused references；正文说明这是上下文和维护建议，不是跨任务有效的质量阈值。规范允许 scripts、references 和 assets；脚本应自包含或写清依赖，并有有用错误提示。

来源：[Agent Skills specification](https://agentskills.io/specification)、[Agent Skills best practices](https://agentskills.io/skill-creation/best-practices)。

### 4. 评估指南建议分阶段建立案例、基线和反馈闭环

官方指南建议案例至少含真实用户 prompt、成功结果说明和可选输入文件；可先从少量案例起步，覆盖不同措辞和边界情形，再根据首轮输出增加客观断言。核心对照是同一任务有 Skill 与无 Skill，或当前版本与旧版本，并尽量使用相同输入和运行条件。可机械验证的条件交由脚本；主观质量由人复阅。记录 pass/fail 的文本证据、耗时、token 和 transcript，分析反复失败/通过的断言及资源异常，并在新迭代重新运行。

来源：[Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills)。

### 5. Agent 评估要区分文本、运行轨迹和最终环境状态

Anthropic Agent eval 指南将 Task 定义为输入和成功条件明确的测试，将 Trial 定义为一次尝试，将 Transcript/Trace 定义为完整交互记录，并将 Outcome 定义为运行结束后的实际环境状态。单看“已完成”的最终回复不能证明外部副作用真实完成；模型输出有变化时，重要任务可重复运行。

来源：[Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)。

### 6. SkillBench 和 SkillJuror 是特定实验条件下的预印本

- SkillsBench v4（arXiv:2602.12670v4）当前摘要称其评测库存包括 87 个任务和 8 个领域；对 18 个模型-harness 配置的匹配比较报告精选 Skills 条件的平均 pass rate 为 50.5%，无 Skills 条件为 33.9%。该数字描述该数据集、精选 Skill、验证器和配置，不能外推到单一团队任务。
- SkillJuror（arXiv:2606.11543 v1）以语义控制变体、匹配多次评测和轨迹证据研究 Skill 组织方式；摘要报告 82 个任务、410 次匹配试验中，渐进披露多出 17 次 verifier 通过，并指出效果取决于任务类型。
- 两者均为 arXiv 预印本，不作为行业保证或定论引用。正文仅用它们说明结构变化、Skill 增益都应对照实测。

来源：[SkillsBench v4](https://arxiv.org/abs/2602.12670v4)、[SkillJuror](https://arxiv.org/abs/2606.11543)。

### 7. NVIDIA SkillEvaluator 的定位和支持状态

当前 NVIDIA 文档列出 Tier 1 格式/宿主检查、Tier 2 重复内容检查、Tier 3 真实 Agent 任务评估，并将其标注为 experimental 和 community-supported on a best-effort basis。正文将其作为分层评估工具的实现例子，未称为行业或跨平台标准。

来源：[NVIDIA SkillEvaluator](https://docs.nvidia.com/skills/skillevaluator)。

## 证据边界与正文处理

- 每个团队应按自己的宿主、模型、工具、输入和权限设置跑案例；本地回归套件不等于跨任务 benchmark。
- 触发、结果质量、执行轨迹、外部副作用和资源成本分别观察，不用一个通过率替代所有判断。
- 渐进披露和指引篇幅均为可测试的设计变量，未写成固定因果规律。
- 正文保留两项预印本的简要数据和限制，避免展开统计推断或把公开论文数字当成项目预期。
- 本轮只研究和修订文本，未运行任何 Agent Skill 评估工具或连接外部项目。
