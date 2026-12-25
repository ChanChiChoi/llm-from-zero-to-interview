# 第二十二册第 38 章：能力包来源、依赖与分发研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：从发布者、包来源、运行依赖、目录路线、版本固定、验收和下线动作解释单个能力包的供应与分发治理。
- 教学案例：会议跟进助手，包括 Skill 指引、可选本地脚本和包外会议 MCP/API 服务。
- 重点核对 Agent Skills、Claude Code Plugin、OpenAI Plugin 和 Microsoft 365 Plugin 的官方文档。厂商产品名相似不意味着包格式、市场、审批和更新合同相同。

## 已核实事实

### 1. 元数据和发布责任由各产品定义

Agent Skills 规范列出 `name`、`description` 及可选的 `license`、`compatibility`、`metadata` 等 frontmatter 字段；`metadata` 由实现方使用，格式规范本身没有定义跨宿主的目录发布、依赖安装和版本更新合同。Claude Code Plugin 有独立的 `plugin.json` 字段，包括 `version` 和宿主 `engines` 声明，并注明版本固定规则受来源类型影响。

来源：[Agent Skills specification](https://agentskills.io/specification)、[Claude Code plugin manifest reference](https://code.claude.com/docs/en/plugins/manifest-reference)。

### 2. 依赖清单不会替代其他运行条件

Claude Code Plugin dependency 指向其他 Plugin，并可声明版本约束；文档把 Plugin 依赖、其代码所需的 npm/Bun 包和安装 Plugin 的用户流程分别说明。不能据此推断依赖声明会自动部署外部服务、安装所有系统环境或发放业务凭据。

来源：[Claude Code plugin dependencies](https://code.claude.com/docs/en/plugins/dependencies)。

### 3. 目录可见、组织分发与公开发布是不同路线

- Claude Code 支持直接发送文件或 ZIP、自建 Git marketplace（可用私有仓库控制访问）及提交至 Anthropic directory 等路线；自建 marketplace 的自动更新取决于用户侧配置，发布方应按版本更新并验证实际安装来源。
- OpenAI Plugin 文档描述 Git/本地 marketplace 源和本地测试，也描述将本地 Plugin 发布到特定 ChatGPT workspace roles；workspace 发布不会因此出现在 ChatGPT/Codex 共用的公开目录。
- Microsoft 365 文档分别说明测试分享、组织分发和 Microsoft Marketplace 路线，并要求选择与目标组件及体验相匹配的路线。测试上传本身不等于生产发布。

来源：[Claude Code publish and distribute](https://code.claude.com/docs/en/plugins/publish)、[OpenAI package your plugin](https://developers.openai.com/plugins/build/plugins)、[Microsoft choose how to publish](https://learn.microsoft.com/en-us/plugins/publish)。

### 4. 版本号和来源固定点不可混为一谈

Agent Skills 的 `metadata.version` 是普通可选 metadata。Claude Code Plugin 清单的 `version` 和 `engines` 各有宿主语义，且 `version` 并不固定所有类型的插件来源。OpenAI Codex marketplace 文档支持用 Git `ref` 或 `sha` 选择源代码，并可在 npm 来源中给出版本范围。Microsoft 测试文档建议对确切的版本化 ZIP 保留身份、版本和本地计算摘要；摘要用于比较字节，不是可信度证明。

来源：[Agent Skills specification](https://agentskills.io/specification)、[Claude Code manifest reference](https://code.claude.com/docs/en/plugins/manifest-reference)、[OpenAI marketplace source fields](https://developers.openai.com/plugins/build/plugins)、[Microsoft validate a package](https://learn.microsoft.com/en-us/plugins/validate-plugin)。

### 5. 验证对象必须对应最终交付物和目标环境

Microsoft 当前验证指南要求验证具体候选 ZIP、确认包身份/版本和组件引用、经兼容路线安装，并以测试身份检查权限和运行结果；ZIP 改动后需重新验证，远端服务变化即使 ZIP 不变也要相关复测。OpenAI 把 Plugin package 提交审查与托管 MCP Server 的工具扫描/变化处理分开；当前文档称服务器首次发布后可每日扫描，符合条件的工具变化通过自动检查后可能生效而无需新包版本，held update、工具新增和工具移除也有各自规则。

来源：[Microsoft test and validate](https://learn.microsoft.com/en-us/plugins/validate-plugin)、[OpenAI upload and submit](https://developers.openai.com/plugins/deploy/submission)。

### 6. 更新或下线操作各自作用于不同对象

Claude Code 文档分别描述 marketplace listing 刷新、已安装 Plugin 更新和移除 marketplace；移除 marketplace 会卸载从该来源安装的 Plugin。OpenAI hosted MCP 更新机制显示包文件与远端工具定义可以分别变化。由此，目录撤下、宿主禁用、卸载包、撤销用户连接及停止远端服务应作为不同处置对象记录，并按目标宿主验证传播范围。

来源：[Claude Code install and manage plugins](https://code.claude.com/docs/en/plugins/install)、[OpenAI hosted MCP server updates](https://developers.openai.com/plugins/deploy/submission)。

## 证据边界与正文处理

- 正文用“会议跟进助手”贯穿来源和发布路径，分类表是教学检查表，不声称为任何平台的标准清单。
- 版本和更新规则仅用于说明所引产品文档中的具体行为，未扩展为跨宿主合同。
- 包格式检查不能证明脚本、身份、远端服务和业务权限都已验证；正文要求测试确切制品、目标体验和测试身份。
- 公开目录审核、组织审批、用户安装、连接授权和运行验证分别记录，不以其中一个状态替代其他状态。
- 没有连接 ChatGPT、Claude、Microsoft 365 或其他外部租户；没有上传、发布、安装、扫描或调用业务服务。
