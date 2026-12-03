# 第 35 章 宿主中的 Skill 发现、触发与执行

上一章讲的是 Skill 文件怎样组织；本章继续追踪这些文件进入 Agent 宿主后发生的事。文件里写着名称、说明、步骤或脚本，并不意味着某个 Agent 已经看见它、选中了它，或有权执行它。发现、调用、读取和执行分别由宿主、模型和运行环境共同完成，必须按实际接口逐段确认。

沿用“准备会议跟进邮件”这个任务：仓库里有一个 `meeting-follow-up` Skill，主文件要求先核对会议记录、区分已确认事项与待确认事项，再生成邮件草稿；`references/style.md` 保存团队语气约定，`scripts/check_recipients.py` 是可选的地址检查脚本。用户提出“整理今天的会议纪要并起草跟进邮件”后，系统要先找到候选 Skill，再决定是否使用、读取哪些文件，以及能否调用脚本。下面各节分别看这条链路。

## 35.1 元数据如何进入候选集合

运行时首先需要知道 Skill 在哪里。常见入口包括本机或项目目录、组织部署位置、已安装的插件包、API 上传的版本，或通过协议服务器公开的资源。宿主按自己的配置和产品规则确定搜索范围；同一个 `SKILL.md` 放在不同位置，可能只对当前项目、当前用户或某类会话可见。Agent Skills 格式本身不规定这些目录，也不定义所有宿主都要实现的扫描算法。

发现文件后，宿主可以先把 Skill 的名称和描述整理成候选目录，供模型或调用方判断是否相关。比如模型看到 `meeting-follow-up` 及“从会议记录中提取确认事项并起草跟进邮件”的描述后，才有线索把当前请求与它联系起来。有的环境还会给出文件路径或版本引用；有的则通过宿主 API 传递候选列表。元数据是否会进入模型上下文、何时更新、同名项怎样处理，都是具体宿主合同的一部分。

Claude Code 文档列出个人、项目、嵌套目录、组织管理目录和插件等加载位置；不同位置对应不同会话范围。该产品还支持由 MCP Server 提供 Skill，但要求 Claude Code v2.1.331 或更高版本，支持文件通过 MCP Resources 读取。Responses API 的 Shell 文档则说明，它会把可用 Skill 的 `name`、`description` 和 `path` 加入用户提示上下文；Agents API 使用沙箱中的 capability directories，由 harness 搜索 `SKILL.md` 并提供已发现 Skill 的名称和描述。三者虽然都能从相似文件格式开始，候选进入运行时的路径并不相同。[Claude Code Skills 文档](https://code.claude.com/docs/en/skills)；[OpenAI API Skills 文档](https://developers.openai.com/api/docs/guides/tools-skills)

## 35.2 自动触发、显式调用与调用控制

候选出现后，还要有一个选择动作。用户可以用产品命令直接点名 Skill，也可以只描述任务，由模型根据候选元数据判断是否适用；宿主也可能通过配置限制哪些 Skill 能被自动选择。这里的“调用 Skill”通常是让模型取得并遵循一组指引，不等于已经执行了其中的脚本或完成了外部操作。

以 Claude Code 为例，普通 Skill 默认既可由用户通过 `/skill-name` 调用，也可由 Claude 在相关时自动调用。设置 `disable-model-invocation: true` 后，模型不会自行调用，用户仍可显式调用；设置 `user-invocable: false` 则会隐藏用户的斜杠命令入口，但 Claude 仍可自动使用。两项控制的是不同方向，且属于 Claude Code 扩展字段，不是开放文件格式要求。Responses API Shell 文档描述的路径不同：模型根据提示上下文中的名称、描述和路径决定是否读取 Skill；开发者也可以在用户任务中明确要求使用某个 Skill，让选择更直接。[Claude Code 的调用控制说明](https://code.claude.com/docs/en/skills)；[OpenAI API 的 Skills in the user prompt 说明](https://developers.openai.com/api/docs/guides/tools-skills)

描述文字因此不仅是标签，也影响模型能否把任务与能力对应起来。写“处理会议”太宽，可能让模型在整理日程或讨论会议安排时误选；写清“从会议记录提取决定、负责人和截止日期，并起草后续邮件”能表达预期输入和结果。应使用一组真实任务提示检查该描述是否召回该用的 Skill，也检查相近但不该使用的请求会不会误触发；这是一种针对目标宿主的测试办法，不存在由格式规范保证的通用触发率。

选择 Skill 与授权执行还要分开。用户显式调用可能控制“何时使用这套指引”，但不能据此推断用户已批准发邮件、改文件或访问外部系统。是否显示审批、谁能调用高影响工具、拒绝后怎样继续，仍由宿主权限和应用策略决定。

## 35.3 从摘要到完整指引的上下文加载

“渐进披露”描述的是一种上下文组织思路：先用短元数据告诉模型有哪些能力；选择某个能力后再读取完整主指引；遇到指引引用的资料时，再按需读取对应文件。它能把目录信息与详细操作内容分开管理，但并不能保证每种宿主都按同样顺序加载，也不能仅凭文件布局推断节省了多少上下文或改善了多少输出。格式层面的文件结构和推荐加载思路见[第 34 章](34-AgentSkills开放文件格式与渐进披露.md)。

仍以会议跟进为例。候选阶段只需让模型知道这个 Skill 负责从纪要生成跟进邮件；选择后读取 `SKILL.md`，模型才知道先提取决定和负责人、再区分确认与待确认事项；只有需要匹配团队语气时，才读取 `references/style.md`。这三步分别减少目录说明、操作步骤和低频参考资料混在一起的情况。它们是理解分层加载的示意，具体何时读取主文件或附属文件，取决于宿主的接口与模型的工具能力。

产品文档呈现了不同实现。Claude Code 普通会话把 Skill 描述放入可用能力上下文，在调用时加载正文；正文加载后会留在会话上下文中。Responses API Shell 则提供可用 Skill 的名称、描述和路径，模型需要时通过 Shell 读取 `SKILL.md`；Agents API 在沙箱可用后由 harness 查找主文件并提供名称、描述，再由模型读取完整指引和支持文件。[Claude Code 文档](https://code.claude.com/docs/en/skills)；[OpenAI API Skills 文档](https://developers.openai.com/api/docs/guides/tools-skills)

也可以通过 MCP 承载 Skill。MCP Skills Extension 目前标为 Beta：服务器声明支持 `io.modelcontextprotocol/skills` 后，客户端才按扩展调用 `skills/list`、`skills/get`，再通过 `resources/read` 读取文件；可选的 `resources/directory/read` 用于列出目录子项。扩展规定发现与传输映射，不规定模型依据什么任务语义选择 Skill 或何时开始使用它。它也给支持该扩展的宿主设了安全要求：来自服务器的 Skill 内容属于不可信输入，进入模型上下文时须标出服务器来源，具体代码执行审批要求见下一节。[MCP Skills Extension 规范](https://skills.extensions.modelcontextprotocol.io/specification/beta/skills)

## 35.4 指引中的脚本与工具如何落到执行环境

主文件中的一段说明、一个支持文件和一段可执行程序是三种不同对象。`references/style.md` 是模型可读取的资料；`scripts/check_recipients.py` 是文件系统里的程序；“用脚本检查收件人地址”则是告诉模型该做什么的指引。只有当宿主提供相应工具、脚本能被运行环境访问且权限允许时，模型才可能把这条指引变成一次程序调用。格式不会自动提供解释器、依赖、工作目录、网络或文件写入权限。

有些宿主还允许在加载指引前运行动态命令。Claude Code 的 `!` 命令注入语法会先经 Bash 或 PowerShell 执行命令，再把输出插入送给 Claude 的 Skill 内容；这是 Claude Code 的产品行为。其 MCP Skill 由服务器提供内容时，文档说明本地 Skill 的 `!` 命令不会运行。OpenAI Responses API Hosted Shell 会把所引用的 Skill 挂载到 Shell 容器；Local Shell 则要求开发者从自己控制的路径提供文件，并实现相应的本地执行适配。相同脚本在这些环境里可能因解释器、依赖或文件路径不同而无法运行。[Claude Code 动态上下文说明](https://code.claude.com/docs/en/skills)；[OpenAI API Skills 文档](https://developers.openai.com/api/docs/guides/tools-skills)

还要检查权限边界。Agent Skills 开放格式不规定统一授权模型。Claude Code 有自己的 `allowed-tools` 扩展，但它遵从该产品的权限配置；MCP Skill 不会因此自动获得同样的工具授权。MCP Skills Beta 扩展进一步要求：宿主必须把服务器内容当作不可信输入并标明来源，不能让 MCP Skill 的指引或其脚本在未经逐 Skill 明确授权时触发本地代码执行，也不能仅凭远端 frontmatter 扩大工具或文件系统权限；若允许读取资源，读取范围须绑定到该 Skill 的来源服务器。Skill 名称也要按来源隔离，不能让远端同名项静默遮蔽本地 Skill。若宿主持久化某个 Skill 的用户批准，批准必须绑定用户确认时该 Skill 声明的文件资源集合（每个资源的 URI 与 digest）；集合后续变化，旧批准失效，宿主须重新征求确认。如果 `resources` 标为 `dynamic`，内容不能绑定到固定文件集合，宿主不能把已有批准视为覆盖服务器此后返回的任意内容。digest 只能核对读取内容是否与服务器清单一致，不能证明服务器或内容可信。OpenAI 的产品安全指南建议审阅 Skill 内容，并对写入或高影响操作设置明确审批。无论使用哪种宿主，都要确认工具清单、运行身份、文件/网络边界、审批方式和拒绝时的处理路径；“Skill 被加载”本身不是授权信号。[Claude Code 工具控制说明](https://code.claude.com/docs/en/skills)；[OpenAI API 风险与安全说明](https://developers.openai.com/api/docs/guides/tools-skills)；[MCP Skills Extension 安全要求](https://skills.extensions.modelcontextprotocol.io/specification/beta/skills)

## 35.5 产品实现的对照维度

下表对照的是各家文档在 2026-12-01 可查到的具体接口。它展示同一类文件可以怎样进入不同运行时，并不表示这些产品共享一套调用协议。

| 实现 | 如何进入运行时与触发 | 完整内容如何读取 | 程序由谁执行 |
| --- | --- | --- | --- |
| Claude Code | Skill 可来自个人/项目/组织目录、插件；Claude Code v2.1.331 或更高版本还支持 MCP Server 提供 Skill。用户可用命令调用，Claude 也可按描述自动选择，具体受产品 frontmatter 和设置控制 | 调用时读取正文；MCP Skill 的支持文件通过 MCP Resources 提供 | 本地 Skill 可用 Claude Code 的动态上下文命令；正文中要求调用的工具由 Claude Code 提供并受其权限设置约束 |
| Responses API：Hosted Shell | 开发者上传 Skill 并以 `skill_reference` 引用，可指定版本；可用 Skill 的名称、描述和路径进入提示上下文，模型据此决定是否读取 | 模型按路径通过 Shell 读取 `SKILL.md` 和需要的支持文件 | Hosted Shell 容器提供运行环境；具体工具和隔离由该环境配置 |
| Responses API：Local Shell | 开发者从自己控制的运行时路径提供 Skill，不能使用 Hosted Shell 的 `skill_reference` 挂载形式 | 模型根据提示中的名称、描述和路径，通过 Shell 读取文件 | 应用开发者负责本地沙箱、命令执行适配、时限与输出限制 |
| Agents API | Skill 目录放在沙箱中，并在会话环境注册父目录；harness 扫描后公开名称与描述，模型选择是否使用 | 模型读取完整指引和支持文件 | 沙箱及其连接的运行时执行命令；目录和安全设置须符合该 API 的要求 |
| MCP Skills Extension | 服务器声明 Beta 扩展能力；客户端看到声明后才可按扩展枚举或请求 Skill | `skills/get` 返回条目，文件经 MCP Resources 读取 | 扩展不提供脚本 Runtime；宿主须标明来源、按不可信输入处理，并对可能触发的本地代码执行逐 Skill 获取明确授权，不隐式扩大工具权限 |

比较或迁移时，至少记录产品/API 或 CLI、文档访问日期、运行环境和权限设置。例如，上传 `skill_reference` 的版本固定方式不能直接搬到本地路径模式；Claude Code 的调用控制 frontmatter 也不能假设会在 Agents API 或 MCP 客户端里生效。实现细节会随产品版本变化，遇到行为差异时应回到对应文档与当前环境核对，而不是把表格当成永久标准。

## 35.6 跨宿主移植与兼容性诊断

把 `meeting-follow-up` 从一种宿主移到另一种宿主时，可以沿一次任务逐层定位问题。不要只问“这个格式支不支持”，因为可读取、可发现、可触发、可执行和结果达到预期，是不同的检查点。

| 检查点 | 要核对什么 | 失败时先查哪里 |
| --- | --- | --- |
| 可读取 | 宿主接受目录结构、`SKILL.md` 与必要的元数据；相对路径指向存在的文件 | 大小写、文件路径、必需字段、宿主自己的扩展字段处理 |
| 可发现 | 文件已放入正确的用户/项目/团队目录、上传槽位、Capability Directory 或已声明扩展的服务器 | 搜索作用域、插件是否启用、目录是否挂载、服务端 capability 是否协商 |
| 可触发 | 正向任务提示能让目标宿主选择它；相似但不相关的请求不会不必要地触发；命令名称和调用控制符合预期 | 描述是否具体、用户调用方式、自动调用开关、同名冲突或模型提示上下文 |
| 可执行 | 所需工具存在，脚本路径/解释器/依赖/工作目录适配，文件、网络和写入权限满足任务 | Runtime 配置、工具注册、依赖安装、沙箱、审批和平台扩展差异 |
| 结果达标 | 关键决定、负责人和待确认事项能按预期保留；拒绝、缺失资料和脚本失败时有可理解的退路 | 指引遗漏、参考资料未加载、调用没有完成、工具输出格式或任务测试样例 |

可以准备少量覆盖常见表述和边界情况的真实任务：一种直接要求起草会议邮件的表达、一种换说法的请求、一种只要求总结但不应生成邮件的请求，以及一种缺少会议记录的情况。观察目标宿主是否选对 Skill、是否读到所需文件、是否按权限执行、结果里有没有把未知事项伪装成决定。若需比较版本，可与不加载 Skill 或上一个 Skill 版本对照；记录输入、宿主和运行条件即可，不必发明跨产品统一分数或阈值。

因此，兼容结论应说明检查到了哪一层：格式有效只说明宿主能解析相应文件；发现成功只说明候选进入目录；触发成功只说明模型或用户选中了它；运行成功还要看工具和 Runtime；任务结果则需单独审阅。把这些状态分开记录，才能判断问题应由 Skill 作者修正文案、集成者调整挂载，还是 Runtime 管理者处理权限和执行环境。
