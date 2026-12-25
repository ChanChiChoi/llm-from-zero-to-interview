# 第 22 册第 51 章研究证据：协议生态演进与开放问题

核查日期：2026-12-08

研究范围：协议、API、SDK、目录和扩展的版本/成熟度边界；能力发现、身份与信任；Agent Skill 文件格式和宿主兼容；工具评测覆盖范围及可复核的维护方法。

检索方式：2026-12-08 使用 Web 搜索与官方资料定向检索，关键词包括 `MCP latest stable spec release roadmap next release Dec 2026`、`A2A latest release roadmap v1.1`、`MCP tasks extension draft capability negotiation`、`MCP skills extension beta SEP final`、`Agent Skills specification allowed-tools evaluation baseline`、`MCP registry preview status`、`BFCL V4 last updated benchmark commit`、`ToolSandbox stateful MCPAgentBench DynamicMCPBench evaluation`。协议和产品状态以发布记录、当前规范/路线图、产品官方文档核验；评测特性以原始基准页面或论文核验。动态事实注明访问日期，不把 proposal、roadmap 或论文结论写成已发布的通用合同。

## 版本与成熟度证据

- [MCP 规范发布记录](https://github.com/modelcontextprotocol/modelcontextprotocol/releases)：截至 2026-12-08，最新稳定协议修订为 `2026-07-28`。这是正式规范状态，不表示每个 SDK、Host 或 Server 已完成迁移。
- [MCP 当前 Roadmap](https://modelcontextprotocol.io/development/roadmap)：页面标注最后更新为 2026-11-16，下一版规范的目标日期为 2027-03-30；页面明确路线图是当前方向而非承诺。它可说明维护者正在优先处理什么，不可据此声称能力已发布。
- [MCP Tasks extension `2026-07-28`](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)：页面状态为 Draft；客户端与服务端需声明扩展能力，服务端逐请求决定是否返回异步 Task。它是可选扩展，不是所有 MCP 实现默认提供的核心行为。
- [MCP Registry 官方说明](https://modelcontextprotocol.io/registry/about)：截至核查日仍标注 Preview，并说明 GA 前可能发生破坏性变化或数据重置。公共 Registry 存储公开服务的 metadata，不托管内部私有 Server；组织私有接入需自行管理目录。
- [A2A 官方 Release 页面](https://github.com/a2aproject/A2A/releases)：截至 2026-12-08，最新正式规范修订为 `v1.0.1`（2026-05-26）。A2A 规范修订号与请求中使用的 `A2A-Version` Major.Minor 线协议值不同。
- [A2A 官方 Roadmap](https://github.com/a2aproject/A2A/blob/main/docs/roadmap.md)：页面标注最后更新 2026-09-15，列出 v1.1 的协议工作项。它反映计划，不代表 v1.1 已经发布。
- [Claude Platform API versions](https://platform.claude.com/docs/en/api/versioning)：请求的 `anthropic-version` 是厂商 API 合同版本，例如 `2026-10-21`；SDK 可代加请求头。这与 MCP/A2A 版本无关，具体适用平台和模型也须核对。
- [MCP Skills extension 仓库](https://github.com/modelcontextprotocol/ext-skills)：SEP-2640 提案状态为 Final，但扩展规范处于 Beta。二者成熟度标签不同；扩展还要求 Host/Server 声明能力、验证内容完整性并应用自己的信任策略。

## 能力格式、目录与信任边界

- [Agent Skills Specification](https://agentskills.io/specification)：Skill 至少有 `SKILL.md`，可带 scripts、references、assets；`name` 和 `description` 是必需项，`allowed-tools` 为 experimental，脚本语言支持取决于实现。文件格式兼容不能推出运行行为、工具权限或安全边界一致。
- [Agent Skills skill evaluation guide](https://agentskills.io/skill-creation/evaluating-skills)：建议用现实提示、预期结果和边界输入构造小型用例；同一任务分别在有 Skill、无 Skill（或旧版本）情况下运行，并记录输出、时间和 token，建立可比较的局部基线。它是格式维护方的实用指南，不是普遍质量标准。
- [MCP Registry](https://modelcontextprotocol.io/registry/about)：Registry 为公开 MCP Server 发布发现 metadata；官方说明当前仍处于 Preview。目录条目解决“在哪里、如何安装/连接”的发现问题，不构成端点安全、能力质量或业务授权证明。
- [A2A Agent Discovery](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/) 与 [A2A Enterprise Features](https://a2a-protocol.org/v1.0.1/topics/enterprise-ready/)：Agent Card 与认证信息用于发现/协商；实际身份建立、调用授权和接收端策略仍需实现方处理。

## 工具评测证据

- [BFCL V4 官方榜单](https://gorilla.cs.berkeley.edu/leaderboard)：截至 2026-12-08 页面显示最后更新为 2026-04-12，并将复现代码固定在 commit `f7cf735`/`bfcl-eval==2025.12.17`。排行榜结果依赖所用类别、代码、模型和时间；页面总分不是所有生产安全/可靠性问题的统一度量。
- [ToolSandbox (NAACL Findings 2025)](https://aclanthology.org/2025.findings-naacl.65/)：包含有状态工具执行、工具之间的隐式状态依赖、交互式用户和中间/最终里程碑；它能展示任务链行为，但实验仍受论文模拟环境和任务集限制。
- [MCPAgentBench (REALM 2026)](https://aclanthology.org/2026.realm-1.51/)：依据真实 MCP 定义构造任务与模拟工具，并加入候选工具干扰项，重点检查选择与多步调用。这不是生产 MCP 服务可用性/安全性的测量。
- [DynamicMCPBench (EMNLP Industry 2026)](https://aclanthology.org/2026.emnlp-industry.202/)：在 live MCP Server 上生成/运行任务并按可观察效果检查轨迹；论文的示例评测是 24 个模型、121 个 Server、750 个任务。它提供可按自有 Server 重跑的框架，论文数据不能直接替代本企业评测。
- [CAREFUL-Bench (arXiv 预印本，2026-11)](https://arxiv.org/abs/2611.02978)：作者针对 BFCL 的一个多轮模拟评测指出，最终状态检查可能漏掉中间的重复写入或未请求的破坏性调用。这是该预印本对特定 BFCL 评测设置的分析，不是对全部 BFCL 类别的否定；它支持的工程问题是评测应检查调用轨迹、副作用和确认过程。

## 证据边界

发布记录能支持何时发布和发布方定义的版本；文档/SDK 矩阵能支持某实现声明支持什么；路线图只支持维护者的计划；基准论文只支持作者固定实验环境下的结论。跨版本兼容、互操作、授权安全和生产价值仍要在目标 Host、SDK、Server、模型及实际任务上复核。正文用最新状态示例讲判断方法，更新时应按本记录的来源重新检查日期和状态。
