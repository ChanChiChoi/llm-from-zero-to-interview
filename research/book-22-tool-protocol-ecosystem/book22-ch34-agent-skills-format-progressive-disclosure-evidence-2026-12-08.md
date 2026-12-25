# 第二十二册第 34 章：Agent Skills 格式与渐进披露研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节目标：沿一个会议跟进 Skill 从建目录、写元数据、引用支持文件到宿主加载、校验和评估的路径，解释开放格式能保证什么、宿主仍需负责什么。
- 证据基线：当前 Agent Skills 在线格式规范；该规范页面没有在本次核验中读取到固定版本号，正文以查阅日期标记，并将产品/SDK 行为限制在相应文档。
- 研究问题：最小 Skill 目录和字段合同；格式规范中的渐进披露建议；文件组织与加载/执行权限边界；reference validator 的检查范围；如何对真实任务做对照评估。

## 已核实事实

### 1. Skill 目录与字段合同

Agent Skills 规范要求目录至少包含 `SKILL.md`，该文件由 YAML frontmatter 和 Markdown 正文组成；`scripts/`、`references/`、`assets/` 是按需采用的目录约定，允许其他文件和目录。必需字段为 `name`、`description`：名称为 1–64 字符、使用小写字母/数字/连字符、不能首尾为连字符或含连续连字符，且必须与父目录名一致；描述为 1–1024 字符，应说明做什么和何时使用并含帮助识别任务的关键词。可选字段包括 `license`、`compatibility`（最多 500 字符）、`metadata`（字符串到字符串映射）和实验性的 `allowed-tools`。规范明确 `allowed-tools` 的支持会因 Agent 实现而不同。

规范的 Markdown 正文没有固定章节要求，建议按需写步骤、输入输出例子和边界情形。`references/` 可放按需阅读的文档；`assets/` 可放模板、图像和数据；`scripts/` 可放可执行代码，其运行语言支持取决于 Agent 实现。Skill 文件夹与这些目录不会自动提供 Host、外部数据、服务身份、沙箱或运行授权。

来源：[Agent Skills Specification](https://agentskills.io/specification)。

### 2. 渐进披露中的建议值与宿主边界

规范说明常见的分层加载路径：启动时向 Agent 提供约 100 tokens 的 `name` / `description` 元数据；Skill 被激活后读取完整 `SKILL.md` 正文（建议低于 5000 tokens、主文件低于 500 行）；任务需要时再读取文件资源。规范给出的是文件组织与加载设计指导，不强制所有宿主采用同一发现路径、触发器、读取 API 或文件权限。Anthropic 的工程文章把元数据→主文件→被引用文件的流程作为 Claude 的实例介绍；该流程应标注为产品示例，不能推广成所有 Agent 的运行规则。

来源：[Specification: Progressive disclosure](https://agentskills.io/specification#progressive-disclosure)、[Anthropic Engineering: Equipping agents with Agent Skills](https://www.anthropic.com/research/equipping-agents-for-the-real-world-with-agent-skills)。

### 3. OpenAI API 中的特定 Skills 接入方式

OpenAI API Skills 文档区分 hosted shell、本地 shell 和 Agents API sandbox：hosted shell 可附加已上传的 Skill 版本；local shell 从受控运行环境中的本地 Skill 路径提供文件；Agents API 从 sandbox 配置的 capability directories 发现 Skill。它们说明相同文件格式可以有不同挂载和执行合同，不属于 Agent Skills 文件格式的普遍保证。

来源：[OpenAI API Skills Guide](https://developers.openai.com/api/docs/guides/tools-skills)。

### 4. 格式校验与行为评估

Agent Skills 规范推荐使用 `skills-ref validate ./my-skill` 检查 `SKILL.md` frontmatter 和命名约束。`skills-ref` 仓库说明这是演示用的参考库，不建议当作生产校验服务；它不是模型/宿主端到端测试。

Agent Skills 的输出质量指南建议为真实用户消息设计任务，测试不同说法及边界案例，并将启用 Skill 与不启用或旧版本作对照。指南示例把 `evals/evals.json` 放在 Skill 目录内，把每轮结果组织在相邻的 workspace；它明确是创建/评估流程示例，不是开放 Skill 文件格式要求。评估要看输出质量，也可以记录时间和 token 成本；这些证据需结合模型、宿主、工具、输入和评分方式解释。

来源：[Agent Skills Specification: Validation](https://agentskills.io/specification#validation)、[`skills-ref` README](https://github.com/agentskills/agentskills/blob/main/skills-ref/README.md)、[Evaluating skill output quality](https://agentskills.io/skill-creation/evaluating-skills)、[Best practices for skill creators](https://agentskills.io/skill-creation/best-practices)。

## 证据边界与正文处理

- Agent Skills 当前公开规范页面未在本次检索中提供固定修订版本号，因此正文标记本次核对日期，并避免将当前页面内容描述成不可变标准版本。
- “约 100 tokens”“低于 5000 tokens”“低于 500 行”均按规范建议值处理，不当作解析器强制上限或性能保证。
- 文件格式通过不代表宿主触发、引用路径访问、脚本执行、外部权限或安全审查都通过。格式校验、目标宿主试运行、任务输出对照分别回答不同问题。
- `skills-ref` 仅作为参考工具说明；其仓库自身说明为演示用途、不供生产使用。本轮未安装、运行该工具或执行 Skill 评测。
- Anthropic 和 OpenAI 文档仅作为各自产品的运行示例，不代表其他 Agent 使用相同发现、挂载和触发规则。
