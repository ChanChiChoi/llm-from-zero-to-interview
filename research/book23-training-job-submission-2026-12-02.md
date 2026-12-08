
# Book 23 训练任务提交研究记录

- 日期：2026-12-02
- 范围：第 17 章 TrainingJob 提交契约、镜像、命令/参数、schema 校验和队列 handoff
- 检索口径：使用 Kubernetes/Kueue 官方文档及 JSON Schema 官方文档说明具体语义；TrainingJob 是平台设计概念，不视为标准 API。

## 镜像标识

[Kubernetes Images](https://kubernetes.io/docs/concepts/containers/images/) 说明 tag 可以移动，digest 是镜像内容的不可变标识；tag 和 digest 同时出现时拉取按 digest。Digest 让相同镜像内容可被重新引用，但不固定宿主机驱动、硬件、节点运行时、挂载数据或完整训练结果。

文档还说明 `imagePullPolicy` 在对象首次创建时默认化并不会随以后 tag 变化自动更新。提交系统应记录 image reference/digest 和有效 pull policy，不把 `latest` 或 tag 本身作为完整运行环境身份。

## 容器 command/args

[Kubernetes Define a Command and Arguments](https://kubernetes.io/docs/tasks/inject-data-application/define-command-argument-container/) 说明 Pod `command` 和 `args` 会覆盖镜像默认 command/arguments；`command` 对应 image ENTRYPOINT，`args` 对应 CMD；`command`/`args` 不代表默认经 shell 执行，需 shell 语义时要显式调用解释器。结构化参数有利于解析和审计，但不能独立保证命令安全。

## 队列准入

[Kueue Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/) 描述 Kueue Workload 准入会检查 quota reservation、ResourceFlavor、拓扑可用性（启用 TAS 时）以及可配置 AdmissionChecks。提交阶段的 schema 校验、准入决策和运行期资源/镜像/数据访问是不同阶段。

## Schema 校验

[Understanding JSON Schema (Draft 2020-12)](https://json-schema.org/understanding-json-schema/) 介绍 `required`、type、enum 等结构验证关键字，以及 default 等并不自动改变实例的注解/说明语义。结构 schema 可验证数据形状，不能证明镜像存在、用户有数据权限、quota 可用或 checkpoint 可写。

## 尚需按部署验证

- Kubernetes API server、admission webhook、队列 controller 和 GPU operator 的版本/feature gate 决定服务端验证和准入行为。
- 工作负载 schema、模板和配置默认值属于平台 API；保存模板 ID/version 与最终有效 spec/config 的内容引用，才能解释当次运行。
- Git branch、数据别名、镜像 tag、可写路径可移动；提交时需冻结为 commit/snapshot/digest 或记录解析快照。
- GPU 数量、每节点 worker 和 world size 的关系受 launcher、CPU worker、pipeline/MoE rank 结构和资源类型影响；按具体 launcher/profile 校验，不用通用等式。
- 幂等性键的作用域、保留时间和冲突语义属于 API 设计，应与重复提交的实际生命周期一致。

## 2026-12-08 补充核验：提交引用解析、校验与 handoff

- 检索日期：2026-12-08。
- 范围：复核镜像 tag/digest 与 pull policy、Kubernetes command/args 与 shell、Kueue Admission、JSON Schema 注解/default，以及 Git branch 对 commit 的指向关系。检索主题包括 Kubernetes image digest/pull policy、container command arguments shell、Kueue admission quota ResourceFlavor、JSON Schema default validation、Git branch head commit。
- 证据口径：官方文档描述各自项目行为；“提交时解析别名、保存最终配置、采用幂等冲突策略”等为平台设计建议，不能说成 Kubernetes/Kueue 的统一 API 要求。

### 提交字段的结构与解析

- Kubernetes, [Images](https://kubernetes.io/docs/concepts/containers/images/)，官方文档检索日期 2026-12-08。tag 可以移动，digest 是指向特定镜像内容的固定标识；给出 tag 与 digest 时按 digest 拉取。imagePullPolicy 的默认值在对象创建时设置，后续仅改 image 不会自动重算该字段。支持要求提交系统记录原始引用、解析 digest 和最终 pull policy；digest 不证明节点驱动、硬件或数据已固定。
- Kubernetes, [Define a Command and Arguments for a Container](https://kubernetes.io/docs/tasks/inject-data-application/define-command-argument-container/)，官方页面标注最近修改 2024-04-17，检索日期 2026-12-08。Pod command/args 覆盖镜像默认 command/arguments，对应 ENTRYPOINT/CMD；需要 pipeline 或 shell 脚本时显式启动 shell；Kubernetes 还定义 command/args 中的 $(VAR) 环境变量展开。支持解释结构化 argv 与 shell parsing 的差异，不能据此声称命令数组天然安全。
- Git, [git-branch 2.56.1](https://git-scm.com/docs/git-branch)，在线手册检索日期 2026-12-08。branch head 指向一个 commit；创建/更新 branch 会移动其指向。支持在提交阶段将 branch 名解析并保存 commit 的建议，不支持将 branch 名本身当作不可变代码身份。
- JSON Schema, [Schema annotations and comments](https://json-schema.org/understanding-json-schema/reference/metadata)，Schema 官方文档检索日期 2026-12-08。default、description 等 annotation 不直接执行结构验证，default 不会仅因出现在 schema 中就自动补进实例。支持将“Schema 描述值”和“平台解析并写入最终有效配置”分开说明。
- JSON Schema, [format](https://json-schema.org/understanding-json-schema/reference/type)，文档检索日期 2026-12-08。format 默认表达 annotation；validator 可配置为 assertion。支持提醒 URL/digest 等语义校验须核对 validator 配置，不能仅因 schema 写了 format 就假设一定拒绝无效值。

### 队列与权威准入

- Kueue, [Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/)，官方文档检索日期 2026-12-08；页面标注更新于 2026-10-29。Admission 可以包含逻辑 quota reservation、启用时的 Topology-Aware Scheduling 物理资源可用性，以及可选 AdmissionChecks；在检查 Ready 后再进入 admitted。支持把提交 schema/授权、准入和 Pod 启动分成不同阶段；不支持把 Kueue 视为训练平台完整的提交 API 或镜像/数据运行期 validator。
- 当前文档描述的 Kueue 具体 API、Admission gate 与 TAS 行为会随部署版本和配置变化；章节避免将单一字段或产品流程规定为 TrainingJob 通用标准。

### 设计建议及证据边界

- 对可移动引用，提交服务可保留用户原始值与解析后的不可变值：镜像 tag → digest，代码 branch → commit，数据别名 → snapshot/version/manifest。未提交的本地工作树要可打包并记录内容，或拒绝提交；这属于平台设计约束，不是 Git 或 Kubernetes 自动替用户完成的冻结。
- 配置记录应保留 template/schema 版本、默认值来源、用户覆盖顺序、平台注入字段、最终配置内容和摘要。单独保存路径或摘要不能代替最终内容；JSON Schema 的 default annotation 不是配置合并器。
- 结构化 command/args 可减少 shell 解析歧义；若任务明确需要 shell，应显式表示解释器及脚本内容，对用户可控值仍做校验和安全约束。
- 幂等 key 同 payload 重试返回同一 Job；同 key 不同 payload 的处理、租户作用域、保留期均是平台 API 的设计决定，不存在统一 Kubernetes 规则。

### 尚待部署验证

- 镜像解析、imagePullPolicy、私有 registry 身份、支持的 CPU/GPU 架构及 admission mutation 需在目标集群确认。
- API server、Admission webhook、Kueue queue/flavor/TAS 版本和配置影响最终准入证据。
- code dirty workspace、数据 snapshot/version、checkpoint URI 和 config snapshot 的稳定性取决于接入平台是否实际生成并保留这些内容。
- validator 是否执行 JSON Schema format assertion、如何注入默认值、是否拒绝未知字段，需在平台 schema 与验证器中单独定义。
- launcher 资源校验只对已声明的 worker/GPU profile 生效，不能用一个简单 GPU-count/world-size 等式覆盖所有训练并行方式。
