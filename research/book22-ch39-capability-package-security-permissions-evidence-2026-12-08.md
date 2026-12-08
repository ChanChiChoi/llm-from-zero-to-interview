# 第二十二册第 39 章：能力包安全边界与权限风险研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：把包内指引、随包代码、宿主工具、连接身份、服务端授权和执行隔离分开审查。
- 教学案例：会议跟进助手读取纪要并更新工单，沿一次业务写入检查能力边界。
- 主要核对 Agent Skills、Claude Code Plugin、OWASP Agentic Applications、NIST SSDF 和 SLSA 官方资料；研究论文作为风险扫描边界参考，不作为通用风险率。

## 已核实事实

### 1. Agent Skills 格式校验不等于安全审查

Agent Skills 规范要求目录至少包含 `SKILL.md`，可选附带 `scripts/`、`references/` 和 `assets/`。规范中的 `allowed-tools` 字段标为 Experimental，并指出不同 Agent 实现的支持可能不同。因此格式字段不能被表述为统一的运行时访问控制或授权保证。

来源：[Agent Skills specification](https://agentskills.io/specification)。

### 2. Claude Code 是能力包执行权限的具体例子，不可外推成通用 Skill 行为

Claude Code 官方安全文档明确说，已安装 Plugin 可用当前用户权限在本机执行代码，也可携带进入上下文的指引；文档列出 hooks、background monitors、mods、MCP/LSP 进程和 `bin/` 等组件。Claude Code 的 permission rules 与 sandbox 约束 Claude 发起的工具调用，但 Plugin 自行运行的代码不自动受同一组规则约束。此合同只说明 Claude Code Plugin，不能推出所有 Agent Skills 宿主都运行脚本或采用相同 sandbox 设计。

来源：[Claude Code plugin security and trust](https://code.claude.com/docs/en/plugins/security)。

### 3. 描述、宿主策略、用户身份和服务端检查各自控制不同对象

Skill 指引表达预期行为；宿主决定工具暴露、调用规则和执行环境；连接身份决定请求代表哪个用户或服务主体；远端 API 仍可检查目标对象和业务规则。正文将读工单和改工单分开解释，要求实际调用由服务端重新授权，不将 Skill 描述、`allowed-tools` 或用户确认当作服务端权限的替代品。

来源：[Agent Skills specification](https://agentskills.io/specification)、[Claude Code plugin security and trust](https://code.claude.com/docs/en/plugins/security)。

### 4. 摘要、签名、来源证明和内容审查证明不同事情

- NIST 官方 SSDF 出版物索引截至核验日期列出 SP 800-218 v1.1 为最终版，SP 800-218 Rev.1 / v1.2 为 2025-12-17 发布的草案。正文因此显式标注版本状态，并将其限定为通用软件供应链参考。
- SLSA v1.2 Build Provenance 说明制品来源信息可描述产物的生成输入、构建过程和构建平台，支持使用方按信任规则验证制品来源。来源证明不能证明指引或代码行为符合业务要求。
- 文件摘要可比较制品字节是否一致，但自身不认证来源或内容；签名需要信任相应密钥和签名者。

来源：[NIST SSDF publications](https://csrc.nist.gov/Projects/ssdf/publications)、[SLSA Build Provenance v1.2](https://slsa.dev/spec/v1.2/build-provenance)。

### 5. Agent 供应链分类和论文数据的边界

OWASP Agentic Applications 2026 的 ASI04 将第三方工具、Plugin、Agent、登记目录与更新渠道纳入供应链风险面。它是威胁分类，不代表某个具体包已被攻击或任意市场整体不可信。

另核对了 arXiv:2601.10338 v1 预印本。作者称从两个公开市场收集 42,447 个 Skills，筛选后分析 31,132 个，使用静态分析与 LLM 分类器标记潜在风险，摘要报告 26.1% 至少出现一种作者定义的漏洞模式，5.2% 出现高严重度模式。其样本反映 2025 年 12 月两个市场的早期快照，分类依赖论文定义和自动检测结果，不等于确认恶意率或当前全行业比例。为保持本章实战定位，正文不把 26.1% 当成行业结论或风险承诺；研究只用于辨认扫描结果不能替代逐包判断这一边界。

来源：[OWASP ASI04](https://genai.owasp.org/agentic-applications-2026/asi04-agentic-supply-chain-vulnerabilities/)、[Agent Skills in the Wild, arXiv:2601.10338](https://arxiv.org/abs/2601.10338)。

## 证据边界与正文处理

- 安全审查要绑定到确切制品、实际文件、宿主版本、连接身份和目标服务；未检查的文件或动态依赖记录为未验证。
- 脚本和 Plugin 的执行范围随宿主变化。正文只把 Claude Code 作为官方产品实例，不套用于所有 Skills/Plugins。
- `allowed-tools`、市场审核、管理员审批、调用确认和 API 授权不是一个安全控制层。
- 静态扫描、格式检查、摘要、签名和构建来源各有覆盖范围，正文没有把任一项描述为充分安全证明。
- 未安装或运行第三方包；未连接真实会议、工单或外部租户。
