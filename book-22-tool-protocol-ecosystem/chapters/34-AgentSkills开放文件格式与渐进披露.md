# 第 34 章 Agent Skills 开放文件格式与渐进披露

上一章把 Skill 放在程序性知识这一层。本章继续看一种具体的开放文件格式：Agent Skills。它把一份主指引和按需使用的支持文件组织成一个目录，让不同 Agent 宿主有机会读取同一套任务材料。

以会议跟进为例：Skill 的主文件说明如何从会议记录整理决定、待办和待确认事项；一个参考文件说明团队对待办字段的约定；一个模板文件提供统一的纪要格式。目录结构能表达这些文件如何归在一起，但是否发现该 Skill、何时加载支持文件、能否运行脚本，仍取决于具体宿主。Agent Skills 格式说明按 2026-12-08 复核的在线规范核对。

## 34.1 Skill 目录与 `SKILL.md` 的角色

Agent Skills 以目录为单位。每个 Skill 目录至少要有一个 `SKILL.md`，其中包括 YAML frontmatter 和 Markdown 指引；`scripts/`、`references/`、`assets/` 等都是可选目录，规范也允许其他文件和目录。[Agent Skills 规范](https://agentskills.io/specification)把 `SKILL.md` 定义为必需入口，把这些辅助目录列为可选组织约定。

会议跟进 Skill 可以有这样的布局：

```text
meeting-follow-up/
├── SKILL.md
├── references/
│   └── action-item-rules.md
└── assets/
    └── recap-template.md
```

目录名 `meeting-follow-up` 标识这个 Skill 的文件夹；`SKILL.md` 提供识别它需要的元数据和任务指引；参考文件和模板只在确实需要时加入。这个文件夹不是一份完整的 Agent 应用：它不自动包含模型、会议数据源、任务系统账户、工具服务或沙箱。格式负责组织文件，宿主和外部服务负责运行环境与实际操作。

## 34.2 必需元数据与可选字段

`SKILL.md` 开头的 YAML frontmatter 为宿主识别 Skill 提供简短信息。Agent Skills 规范只要求 `name` 与 `description`；其他字段都有各自用途和限制，不能将某个平台的扩展字段误写成开放格式的必需项。[规范的 frontmatter 章节](https://agentskills.io/specification#skillmd-format)给出了字段约束。

| 字段 | 状态 | 规范含义与约束 |
| --- | --- | --- |
| `name` | 必需 | 1–64 个字符；使用小写字母、数字和连字符；不能以连字符开头或结尾，不能出现连续连字符；必须与父目录名一致 |
| `description` | 必需 | 1–1024 个字符；应说明 Skill 做什么、适合何时使用，也应包含有助于 Agent 识别相关任务的关键词 |
| `license` | 可选 | 标记许可名称，或引用 Skill 中附带的许可文件 |
| `compatibility` | 可选 | 仅在有具体环境要求时使用，最多 500 个字符；可说明目标产品、系统依赖或网络需求 |
| `metadata` | 可选 | 供额外元数据使用的字符串键值映射；可使用组织自定义字段名，应尽量避免与他人冲突 |
| `allowed-tools` | 可选、实验性 | 用空格分隔预先批准的工具名；Agent 实现的支持可能不同 |

下面是会议跟进 Skill 的最小 frontmatter 示例：

```yaml
---
name: meeting-follow-up
description: Turn meeting notes into a concise recap and action items. Use when the user asks for meeting minutes or follow-up tasks.
---
```

`name` 要和上面的目录名相同；`description` 同时说明用途和适用任务，便于宿主或 Agent 区分它与其他候选项。规范没有把 `version`、`owner`、`permissions`、`workflow` 或 `eval` 规定为通用必需字段。组织可以用 `metadata` 保存自定义值，但其含义由使用方约定；产品也可以提供额外字段，不过这些字段需要查对应宿主文档，不能假定可以移植。

## 34.3 主指引与配套资源的职责

`SKILL.md` 的 Markdown 正文写任务指引。格式没有规定固定的章节模板；规范建议根据任务写入步骤、输入输出示例和常见边界情况。主文件应让 Agent 知道如何开始，以及何时需要查某份辅助材料，而不是把所有细节无条件塞进一个文件。[Agent Skills 规范的正文和目录说明](https://agentskills.io/specification#body-content)分别说明了正文用途及辅助文件约定。

| 文件或目录 | 适合放什么 | 使用时要确认什么 |
| --- | --- | --- |
| `SKILL.md` | 任务入口、主要步骤、输出要求、何时读取哪份文件 | 主指引是否短而清楚，关键条件是否在需要处出现 |
| `references/` | 背景规范、详细规则、长篇技术说明 | 主指引要指出什么情况下读取哪一份；每个参考文件保持聚焦 |
| `assets/` | 可复用模板、图像、示例数据或其他静态资源 | 说明如何选取或填用资源；不要把资源文件误当成指令 |
| `scripts/` | 可重复的代码或文件操作 | 是否写明依赖和运行条件；宿主是否支持脚本语言及相应权限 |

例如，主指引可以要求“先从记录中列出明确决定和行动项；遇到负责人不明的行动项时，读取 `references/action-item-rules.md`；只有用户要求标准格式时才使用 `assets/recap-template.md`”。这样的相对路径让每份文件有明确用途。规范建议从 Skill 根目录引用文件，保持引用深度较浅，避免主文件指向一个目录、再要求 Agent 从多层目录继续猜测下一份资料在哪里。

文件放在同一目录中，不意味着宿主会自动全部读取或运行。`references/` 是可读资料，`assets/` 是静态资源，`scripts/` 才可能包含可执行程序；脚本能否运行还取决于宿主可用工具、解释器、依赖和运行权限。开放格式中的目录名称只帮助组织内容，不会授予执行权限。

## 34.4 渐进披露：分层组织知识与上下文

渐进披露的思路是先让 Agent 看到足以识别相关 Skill 的少量元数据；确认任务相关后，再读取主指引；只有具体步骤需要细节时，才继续读取参考资料或使用其他支持文件。Agent Skills 规范把这一过程分成三个层次，并建议主指引保持适中长度。[规范的 Progressive disclosure 章节](https://agentskills.io/specification#progressive-disclosure)给出的 token 与行数是建议值，不是强制的格式上限。

| 层次 | 读者在文件中对应什么 | 规范给出的说明 |
| --- | --- | --- |
| 识别候选 Skill | `name` 和 `description` | 在启动阶段提供给 Agent；规范以约 100 tokens 描述其规模 |
| 使用主指引 | 激活后读取整个 `SKILL.md` 正文 | 建议正文少于 5000 tokens；主文件建议少于 500 行 |
| 按需取用资源 | 读取被指引引用的文件，或运行适用脚本 | 在任务确实需要时再访问，减少无关细节提前进入上下文 |

回到会议跟进任务：模型先看到“把会议记录整理成简明纪要和待办；用户要求会议总结或跟进时使用”这样的描述；若任务匹配，宿主再让 Agent 读取完整主指引；遇到团队对“已承诺”与“待讨论”的判定规则时，Agent 根据主指引读取对应参考文件；需要规定好的输出版式时，再使用模板。每一层都回应当前任务的新需要。

这种组织方式旨在把通用步骤放在主文件、把低频细节放在可引用资源中，让 Agent 按任务取用信息。它本身不证明模型一定会选择正确文件，也不保证所有宿主都按三个阶段加载。若把说明写得含糊，或宿主不支持路径读取，资源即使存在也可能不会进入当前上下文。Agent Skills 开放规范给出的是组织和加载设计路径；具体宿主如何实现，应查产品文档。Anthropic 的工程文章以 Claude 的启动元数据、激活时读取 `SKILL.md`、随后按需读取支持文件作了教学说明，可帮助理解该路径，但不应把 Claude 的行为当作每个 Agent 的运行规则。[Anthropic Engineering 的 Agent Skills 说明](https://www.anthropic.com/research/equipping-agents-for-the-real-world-with-agent-skills)提供了这个产品实例。

## 34.5 可移植格式与运行时差异

遵循同一文件格式，表示文件结构和标准元数据更容易被不同宿主识读；不代表它们会用同一位置发现 Skill、以相同条件触发、采用相同方法读取引用文件，或提供相同脚本环境和权限。可以把差异分成两层：

| 兼容层 | 需要检查的内容 |
| --- | --- |
| 格式兼容 | `SKILL.md` 是否存在；frontmatter 是否符合标准；目录名、`name`、相对路径和引用文件是否一致 |
| 行为兼容 | 宿主从哪里发现 Skill、怎样挂载或触发、支持哪些扩展字段、如何加载文件、能否运行脚本及其工具和权限是什么 |

同一供应商的不同运行方式也可能采用不同的挂载合同。例如，OpenAI API 文档说明 hosted shell 可附加已上传的版本化 Skill；local shell 要从受控运行环境提供 Skill 文件路径；Agents API 则从 sandbox 中配置的目录发现技能。这些是 OpenAI API 的具体接口行为，不是开放格式对所有宿主的要求。[OpenAI API Skills 文档](https://developers.openai.com/api/docs/guides/tools-skills)列出了各运行方式的差别。

格式校验通过，只能说明文件在所检查的格式规则上有效。它不表示某个宿主会触发该 Skill、可以运行附带脚本、拥有所需外部工具，或已获准执行写入操作。OpenAI API 文档还提醒开发者审阅 Skill 内容，因为指引可能影响规划、工具使用和命令执行；这是该产品的安全指导，也说明文件格式有效与内容可信是两种判断。[OpenAI API 的 Skills 风险说明](https://developers.openai.com/api/docs/guides/tools-skills#risks-and-safety)应按其产品范围阅读。

因此，向另一个宿主移植时，不能只复制目录并检查 frontmatter。还要逐项核实该宿主支持的扩展字段、发现路径、资源加载方式、脚本语言和依赖、网络/文件权限及人工确认机制。第35章会转向具体宿主如何发现、触发和执行 Skill；本节只建立格式兼容与运行时行为之间的边界。

## 34.6 开放规范的边界与版本维护

讨论或维护 Skill 时，先辨认正在引用的材料属于哪种证据：

| 材料 | 可以支持什么 | 不应据此声称什么 |
| --- | --- | --- |
| Agent Skills 开放规范 | 文件结构、标准 frontmatter 字段、目录约定及其建议 | 宿主触发策略、权限系统、执行保证或统一产品生命周期 |
| 作者最佳实践 | 如何从真实任务组织指引、安排支持文件及减少主文件冗余 | 该建议已对所有模型和任务证明更有效 |
| 技能评估指南 | 如何构造样例、变化输入、覆盖边界并进行对照 | 格式必须含 `evals/` 目录，或每个 Skill 必须达到通用分数门槛 |
| 产品/API 文档 | 指定宿主、API、运行模式和版本的发现、挂载及执行行为 | 其他产品必然具有相同运行时合同 |

例如，Agent Skills 评估指南的样例把测试案例放在 Skill 目录内的 `evals/evals.json`，并把每轮运行结果放在 Skill 目录旁的评估工作区；指南还建议使用真实提示、预期输出、不同表述和边界案例。这是一种作者评估流程，不是开放格式的必需目录或字段。[Agent Skills 评估指南](https://agentskills.io/skill-creation/evaluating-skills)给出了这种方法。相似地，最佳实践关于从真实任务提炼步骤、保持主指引聚焦并在需要处引用资料的建议，属于创作指导，而非解析器对所有 Skill 的硬性要求。[Agent Skills 作者最佳实践](https://agentskills.io/skill-creation/best-practices)说明了这些建议。

官方提供的参考命令可以这样运行：

```bash
skills-ref validate ./meeting-follow-up
```

它检查 frontmatter 和命名约束；`skills-ref` 项目把这套工具定位为演示用参考库，不建议直接当作生产校验服务。命令通过也不等于完成端到端验证，更不能证明目标宿主会触发该 Skill、读取引用文件或运行脚本。[Agent Skills 规范的校验说明](https://agentskills.io/specification#validation)和 [`skills-ref` 项目说明](https://github.com/agentskills/agentskills/blob/main/skills-ref/README.md)分别列出检查范围和工具定位。

把 Skill 接进企业 Agent 前，可以按这个顺序做最小验收：

1. **检查文件合同。** 确认目录名与 `name` 一致、必需字段有效、引用的文件实际存在。
2. **检查目标宿主。** 确认它从哪里发现 Skill、何时加载支持文件、有哪些工具和脚本权限；不要从文件格式推断这些行为。
3. **跑代表性任务。** 用正常请求、不同说法和至少一个边界案例试运行，并与不启用 Skill 或上一版的结果比较；检查输出是否改进、耗时或 token 是否值得，以及是否发生了预期外的外部操作。

面试中可以把结论说成一句工程判断：格式校验回答“目录和元数据合不合法”，宿主验证回答“这个产品能否按预期发现和运行”，对照评估回答“加入这份指引后真实任务有没有变好”。引用字段或产品行为时还要记录规范页面、产品/API、适用运行方式和查阅日期；不要把一次格式校验写成全面兼容或安全证明。
