# 第23册第50章：AI Infra 安全治理研究记录

日期：2026-12-02

## 范围

核对身份与授权、Kubernetes Secret 和网络边界、供应链来源证明、GenAI 提示注入/信息披露/Agent 权限以及 AI 风险治理框架。用于修订第50章；不构成法律意见或部署验收证明。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [Kubernetes RBAC Good Practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/) | 官方产品文档 | Secret 的 list/watch 权限也可暴露内容；创建工作负载可能间接使用命名空间内的 Secret、卷和 ServiceAccount；namespace 内边界应视为较弱。 | 具体权限影响需结合 RBAC 规则、准入策略、Pod 安全配置和集群版本判断。 |
| [Kubernetes Secrets](https://kubernetes.io/docs/concepts/configuration/secret/)；[Encrypting Confidential Data at Rest](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/) | 官方产品文档 | Secret data 使用 Base64 表示不等于加密；需显式配置 API 数据静态加密并核验配置。Kubernetes v1.22+ 推荐 TokenRequest API 获取短期、自动轮换的 ServiceAccount token；旧式 ServiceAccount token Secret 是长期凭据机制。 | 挂载、节点访问、权限和控制面配置仍会影响秘密暴露；不能只因资源类型为 Secret 就推定安全。 |
| [Kubernetes Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/)；[Kubernetes Networking Concepts](https://kubernetes.io/docs/concepts/services-networking/) | 官方产品文档 | NetworkPolicy 的实际执行由网络实现/CNI 提供；不支持的网络实现中 API 对象可能无效果。内置策略主要覆盖 L3/L4；不能据此假设实现 TLS、域名级或连接审计控制。 | 应在目标集群确认 CNI 功能、策略收敛行为、hostNetwork 和非 TCP/UDP/SCTP 流量语义。 |
| [Kubernetes Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/) | 官方产品文档 | Audit 记录 API 请求的主体、时间、对象和动作等事件；audit policy 决定事件及记录级别，策略和后端均需配置。 | 审计策略需避免过度记录 Secret/个人数据；API server 审计不覆盖所有应用和模型访问。 |
| [Kubernetes Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/) | 官方产品文档 | Pod Security Standards 提供 Privileged、Baseline、Restricted 三种渐进策略；Pod Security Admission 可按 namespace 选择策略级别。 | 具体执行边界受集群版本、操作系统、准入配置和工作负载兼容性影响；GPU/系统组件可能需要有范围的例外。 |
| [SLSA specification v1.2](https://slsa.dev/spec/v1.2/)；[SLSA Build Provenance](https://slsa.dev/spec/v1.2/build-provenance) | 官方规范 | SLSA 1.2 是当前核对到的规范版本；provenance 描述构建制品的输入、过程、构建器和输出，可供下游校验来源与构建预期。 | Provenance 的存在不证明源代码或制品没有漏洞/恶意行为；保证强度依赖构建平台和具体 SLSA 要求。 |
| [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) | OWASP GenAI 安全项目 2026 风险条目 | 将提示注入界定为输入侧信任边界问题，覆盖用户输入、检索内容和工具输出；其风险结果可包含泄露或工具误用，缓解重点是降低模型权限和限制输出可达边界。 | OWASP 风险分类是安全指南，不是合规认证；输入过滤、提示词和模型训练不能作为唯一安全边界。 |
| [OWASP LLM02:2026 Sensitive Information Disclosure](https://genai.owasp.org/llm2026/llm022026-sensitive-information-disclosure/)；[OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/) | OWASP GenAI 安全项目 2026 风险条目 | 信息披露范围不局限于最终答案，也包括检索片段、工具参数、trace、embedding 和遥测；过度代理权限与可用工具功能、权限范围、自主程度有关。 | 对具体数据法规和保留/删除义务需由组织按适用地区、合同和数据类型单独判断。 |
| [NIST AI RMF GenAI Profile, NIST AI 600-1](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)；[NIST AI RMF overview](https://www.nist.gov/itl/ai-risk-management-framework) | NIST 官方自愿风险管理框架 | NIST AI 600-1 是面向生成式 AI 的 AI RMF 配套 profile，支持组织按生命周期、目标和风险偏好识别并管理风险；NIST 页面说明 AI RMF 1.0 正在修订。 | 该框架不能替代法律义务；需在正文中标明版本/日期，不将其写成强制统一控制清单。 |

## 修订边界

- 不使用无依据的“覆盖率达标”“风险归零”或一票否决安全公式。
- 不提供攻击利用步骤；案例只描述风险路径、控制点和验证证据。
- 将法律/合同义务表述为需按地区、组织和数据类型映射，不推断某种数据处理普遍合法或违法。
- 不声称精确删除训练样本可从已训练模型权重中实现；要求追踪副本、缓存、索引和衍生产物，并由治理责任人定义处置路径。
- 校验日期为2026-12-02；产品文档、框架和风险分类后续可能更新，实施时需按目标版本复核。
