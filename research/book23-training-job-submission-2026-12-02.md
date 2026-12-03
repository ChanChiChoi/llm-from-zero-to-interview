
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
