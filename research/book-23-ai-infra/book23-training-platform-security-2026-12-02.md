# 第23册研究记录：训练平台权限、安全和审计

- 日期：2026-12-02
- 范围：第24章修订涉及的 Kubernetes 授权、身份、Secret、运行时、网络、审计及供应链来源证据。
- 方法：核对 Kubernetes 官方文档和 SLSA 1.2 规范；不记录本册整体审阅进度。

## 来源与发现

### Kubernetes RBAC 最佳实践

来源：[Role Based Access Control Good Practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/)，于 2026-12-02 核对。

- 最小权限、尽量 namespace 范围授权并避免通配符是 RBAC 配置建议；namespace 内边界应按威胁模型理解，不应假设为强隔离。
- 能创建 Pod/Workload 的主体可能间接使用 namespace 内 Secret、ConfigMap、PVC 和任意 ServiceAccount。
- Secret 的 list/watch 也可能返回 Secret 内容。
- 应周期性复核冗余权限和提升路径。正文据此强调“有效权限”而不只看直接角色绑定。

### ServiceAccount 与 Secrets

来源：[Configure Service Accounts for Pods](https://kubernetes.io/docs/tasks/configure-pod-container/configure-service-account/)、[Secrets](https://kubernetes.io/docs/concepts/configuration/secret/)和[Encrypting Confidential Data at Rest](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/)，于 2026-12-02 核对。

- ServiceAccount 是 Pod 进程访问 Kubernetes API 的身份，其访问级别由授权插件/策略决定；可选择关闭 API 凭据自动挂载。
- Secret 只会在 Pod 请求时发给相应节点；特权容器可访问节点上使用的 Secrets，因此特权工作负载需要特别控制。
- Kubernetes API 对象默认可被以明文形式保存在 etcd；Secret 静态加密要按集群配置启用，且不等同于挂载容器文件的存储加密。
- 正文区分 Kubernetes API ServiceAccount 与云服务工作负载身份集成，不将前者等同于云身份。

### Pod Security Standards

来源：[Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/)，于 2026-12-02 核对。

- Kubernetes 提供 Privileged、Baseline、Restricted 等 profile；它们约束 Pod 配置和安全上下文。
- Pod profile 不是完整 sandbox 或内核/设备隔离保证。正文将其作为 admission/runtime 基线之一，并要求按威胁模型评估更强隔离。

### NetworkPolicy

来源：[Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/)，于 2026-12-02 核对。

- NetworkPolicy 的实施依赖支持该 API 的网络插件，表达的是 Pod 连接允许规则。
- API 不提供完整 FQDN/L7 策略或连接日志等能力；协议覆盖及既有连接处理存在实现边界。
- 正文把默认拒绝描述为明确选择且需要验证的策略方案，不宣称任意 NetworkPolicy 自动封锁整个任务或集群。

### Kubernetes Audi

来源：[Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/)，于 2026-12-02 核对。

- API Server 审计可记录用户、时间、资源、动作等请求阶段事件；audit policy 决定匹配规则和数据级别，后端负责日志保存。
- Request/RequestResponse 级别可能包含请求/响应体，详细度与敏感数据暴露、内存和事件量存在权衡。
- Kubernetes API audit 不覆盖对象存储、容器进程、外部模型仓库等所有数据访问。正文要求跨系统 task/request ID 关联并避免日志记录秘密载荷。

### 镜像 digest、签名与 SLSA provenance

来源：[Kubernetes Images](https://kubernetes.io/docs/concepts/containers/images/)、[Sigstore Cosign 验证](https://docs.sigstore.dev/cosign/verifying/verify/)和[SLSA Build Provenance 1.2](https://slsa.dev/spec/v1.2/build-provenance)，于 2026-12-02 核对。

- Kubernetes 文档指出 image tag 可重新指向其他内容，而 digest 是镜像内容哈希并保持固定。
- Sigstore Cosign 验证可按配置检查签名身份/issuer，并验证签名声明的容器镜像 digest；签名验证策略仍需由消费者定义。
- SLSA provenance描述 builder、构建输入、依赖与产物，供消费者验证来源和重建所需信息；它不是漏洞扫描或无恶意代码保证。
- 正文分别解释 digest、signature/attestation 和 vulnerability scanning 的证据范围，不将其中任一项称作完整安全结论。

## 采用的写作结论

- 将安全写成由多个控制责任方构成的生命周期，覆盖 submit/admission/runtime/artifact。
- 区分平台策略层的属性授权与 Kubernetes RBAC 的 API 授权能力。
- 权限复核需要检查创建 workload、选择 ServiceAccount、挂载 Secret 等间接路径。
- 数据分类、artifact declassification、审计留存和审批级别属于组织策略，不赋予普适数值。
- 说明 Pod Security、NetworkPolicy、Kubernetes audit 和 Secret 的机制边界。
- 审计事件关联 actor、initiator、task、resource、decision、policy version 和 request ID，同时不复制秘密值和敏感样本。
- 事件响应包括任务止损、凭据撤销、产物隔离、证据保全和修复复核。

## 未验证边界

- 未审计本仓库任何实际集群、IAM、Secret Manager、CNI、registry 或云身份集成。
- 未对某一行业合规要求或保留期作规范性判断。
- SLSA provenance 的可验证程度依赖 builder 与消费者信任配置；本章不为具体实现做安全认证结论。
- 镜像漏洞风险需要按可利用性和运行环境评估；正文不设置固定 CVE 数量门槛。

## 2026-12-08 补充核对

### Kubernetes 工作负载创建与 ServiceAccount 间接权限

来源：[Role Based Access Control Good Practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/)、[Service Accounts](https://kubernetes.io/docs/concepts/security/service-accounts/)，于 2026-12-08 核对。

- Kubernetes RBAC 最佳实践指出，能创建 Pod 或管理 Pod 的工作负载资源，可能间接获得同一 namespace 内 Secret、ConfigMap、PersistentVolume 的挂载能力，以及任意 ServiceAccount 在 API 中的权限。
- ServiceAccount 是供工作负载和自动化使用的身份；没有在 Pod 上指定时，Pod 使用所在 namespace 的 default ServiceAccount。Kubernetes ServiceAccount 与云端身份不是自动等价关系，外部服务访问还需要相应信任集成。
- 正文用 TrainingJob 控制器约束最终 Pod 作为一种平台设计示例；该做法不是 Kubernetes 对所有自定义 TrainingJob API 的自动保证，实际实现需检查控制器和 admission 行为。

### NetworkPolicy 的实现与能力边界

来源：[Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/)，于 2026-12-08 核对。

- NetworkPolicy 规则面向网络连接；Kubernetes 文档说明其定义在 L4（TCP、UDP，以及受插件支持时的 SCTP），并要求集群网络实现支持相应 NetworkPolicy 行为。
- Kubernetes 1.37 网络策略 API 没有按 Kubernetes Service 名称选择目的地的标准规则，也没有标准化记录允许/拒绝连接事件的能力；文档将域名/TLS/应用层控制等列为需要其他网络或 L7 组件支持的场景。
- 策略对已有连接发生变化时的影响由网络插件实现决定。正文因此要求验证实际 CNI/代理行为，不把 YAML 文件存在等同于流量已受控。

### Kubernetes 审计覆盖面与记录详细级别

来源：[Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/)，于 2026-12-08 核对。

- Kubernetes 审计事件起始于 kube-apiserver，可记录用户、使用 Kubernetes API 的应用和控制平面的活动；审计策略决定记录哪些事件以及元数据、请求体或响应体，后端保存事件。
- 详细审计会增加 API Server 内存和事件处理开销；Request/RequestResponse 级别可能包含请求或响应内容。正文强调在 Secret、ConfigMap 等对象上避免意外记录敏感载荷。
- 审计源于 Kubernetes API 请求。正文将“对象存储读取、容器内部行为、其他模型仓库调用需要由对应服务补充记录”作为基于服务观测边界的设计结论；未审计任何特定平台的审计完整度。

### 镜像 digest、Cosign 身份验证与 SLSA provenance

来源：[Kubernetes Images](https://kubernetes.io/docs/concepts/containers/images/)、[Sigstore Cosign Verifying Signatures](https://docs.sigstore.dev/cosign/verifying/verify/)、[SLSA Build Provenance 1.2](https://slsa.dev/spec/v1.2/build-provenance)，于 2026-12-08 核对。

- Kubernetes 文档说明 tag 可以移动，而 digest 是镜像内容哈希并固定特定内容。digest 解决内容识别问题，不证明构建来源或漏洞状态。
- Cosign 文档展示可按证书身份和 OIDC issuer 验证签名，并核验签名 payload 中的镜像 digest；企业仍需配置自己的信任身份和接受规则。
- SLSA Build Provenance 描述 builder、构建定义、输入依赖和产物 subject，支持消费者核对来源是否符合预期；它不是漏洞扫描或无恶意行为证明。
- 正文把 digest、签名、provenance 和漏洞扫描分开展示，避免把任何一类证据误作通用安全结论。

### Pod Security 与 Secret 静态加密

来源：[Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/)、[Encrypting Confidential Data at Rest](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/)、[Secrets](https://kubernetes.io/docs/concepts/configuration/secret/)，于 2026-12-08 核对。

- Pod Security Standards 约束 Pod 安全上下文和相关配置；Kubernetes 文档指出沙箱保护依赖运行时方法，Pod profile 不等同于通用沙箱定义。
- Kubernetes API 持久化资源默认可能以明文表示存入 etcd；启用 API 静态加密由集群 encryption provider 配置决定。挂载到容器的文件系统/卷加密是另一层机制。
- 正文把 API 数据、Secret 的授权与挂载、容器卷加密分开讲解；未检查任何具体集群的 etcd 或 KMS 配置。

## 未验证边界补充

- 未检查本仓库所对应的训练平台、Kubernetes 集群、CNI、容器运行时、云身份联邦、密钥系统或对象存储审计配置。
- Kubernetes 官方文档描述标准 API 和当前文档边界，具体网络行为、厂商扩展和工作负载集成需结合部署版本验证。
