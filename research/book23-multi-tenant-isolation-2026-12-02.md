
# Book 23 多租户隔离研究记录

- 日期：2026-12-02
- 范围：第 14 章共享 AI Infra 的租户边界、Kubernetes 控制面与数据面隔离、数据及模型产物治理
- 检索口径：以 Kubernetes 官方文档和 NIST 原始出版物为准；把平台自定义组件和组织政策标为实现选择。

## Kubernetes 多租户边界

[Kubernetes Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/) 将多租户视为信任、资源共享、实现成本和运维复杂度之间的选择。Kubernetes 不提供一个通用的 Tenant API 概念；Namespace 提供 API 对象分组，并成为 RBAC、NetworkPolicy 等策略的作用域。Namespace 模型仍需配置其他控制面和数据面机制。Kubernetes 文档列出 Namespace 隔离与虚拟化控制面等模式，也指出互不信任的租户可能需要专用集群/硬件；这不是一刀切要求，应由威胁模型和成本评估决定。

同一文档指出，控制面授权失误可能让租户修改或绕过其他策略；在多团队共享中应采用最小权限。Pod 创建权限也需要审查，因为用户可能通过创建工作负载间接使用同一 Namespace 的 Secret 或影响可调度节点。

[Kubernetes Resource Quotas](https://kubernetes.io/docs/concepts/policy/resource-quotas/) 为 Namespace 资源申请及对象数量提供限制；它不直接等于设备物理专属、实时可用量或完整性能隔离。本书第 13 章已经展开队列、公平性和 GPU 配额语义。

## 身份、RBAC 和工作负载准入

[Kubernetes RBAC Good Practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/) 建议精确授予 API verbs 与资源权限，尤其谨慎授予创建/修改工作负载和角色的权限。需要进一步限制用户可提交的 PodSpec 时，可结合 admission 策略；RBAC 控制谁能调用 API，不负责验证全部业务属性。

[Kubernetes Application Security Checklist](https://kubernetes.io/docs/concepts/security/application-security-checklist/) 建议工作负载使用专属 ServiceAccount，若不需访问 Kubernetes API 则关闭自动 token 挂载；也建议避免 privileged、限制权限提升、采用需要的网络策略和镜像扫描/签名。具体设置要按应用和集群兼容性配置。

## 网络和运行时策略

[Kubernetes Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/) 与官方 [Security Checklist](https://kubernetes.io/docs/concepts/security/security-checklist/) 支持通过策略限制 Pod 入站和出站通信，但 NetworkPolicy 需要 CNI/网络实现实际支持与执行；存在 API 对象不能单独证明网络已被限制。传输加密能力也依 CNI/其他网络层能力配置。

[Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/) 提供 Privileged、Baseline、Restricted 等策略层级。它们约束 PodSpec 中的安全设置；并不替代网络、数据授权、镜像来源或集群/节点隔离。官方安全清单还建议对适用工作负载使用 seccomp，以及按运行环境选择 AppArmor/SELinux。

## Secret 的持久化与访问边界

[Kubernetes Secrets](https://kubernetes.io/docs/concepts/configuration/secret/) 指出，Secret 值采用 Base64 编码，默认在 etcd 中不加密；可访问 etcd 或具有 API 权限的身份可能读取它们。对 Namespace 内有权限创建 Pod 的用户，需考虑其通过新工作负载间接消费该 Namespace Secret 的路径。官方建议配置 API 数据静态加密、最小 RBAC、限制 Secret 注入到需要的容器，并评估外部 Secret provider。

[Kubernetes Encrypting Confidential Data at Rest](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/) 的加密范围是 Kubernetes API 持久化资源，不自动加密挂载到 Pod 的文件系统数据。静态加密解决磁盘/etcd 侧保护，不替代 API 授权、运行时使用控制或密钥管理。

## 数据来源、模型产物和隐私风险

[NIST AI RMF Generative AI Profile (NIST AI 600-1)](https://doi.org/10.6028/NIST.AI.600-1) 建议记录数据来源、质量、模型训练与使用上下文，并评估训练样本输出、模型提取、成员推断以及敏感信息暴露等隐私风险。它支持对数据与模型产物建立 provenance 和风险评估流程，但没有给出“所有模型/Checkpoint 必须自动继承训练数据最高等级”的通用分类规则。

因此，正文把 checkpoint、模型权重、adapter、embedding、评估结果和日志纳入资产血缘与访问政策；具体分类、许可、跨租户共享和使用目的由组织政策、数据合同和风险评估决定。

## 尚需按部署验证

- Kubernetes 版本、CNI、CSI/对象存储、Secret provider、Admission controller 和节点运行时决定策略能否在数据面生效。
- RBAC 只约束 Kubernetes API 动作；平台入口、云 IAM、数据网关和 artifact registry 还要独立配置。
- MIG、时间片、GPU 专属节点等设备边界和能力已在第 12 章讨论，不从 Namespace 推断。
- 法规、数据保留、跨区域、模型产物分类和导出限制须按实际司法辖区、合同和组织政策核对；本文不宣称通用法律结论。

