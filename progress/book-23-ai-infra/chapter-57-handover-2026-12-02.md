# 第23册第57章交接记录

## 本次完成

- 重写模型仓库与发布系统设计，覆盖需求与边界、控制面/数据面、ModelVersion/ArtifactSet/Evidence/Release/Deployment/Alias 对象关系、候选注册、manifest、血缘来源证明、质量策略、审批、状态机、跨系统幂等、canary、A/B、回滚、安全、保留删除、可用性和端到端故障走读。
- 明确 ModelVersion、Release 和 Rollout/Deployment 状态相互独立；发布时解析可变 alias，并将固定版本与 artifact digest 写入 Release。
- 将跨元数据数据库、对象存储和部署平台的发布过程描述为带幂等、outbox/重试、补偿与对账的协调流程。
- 删除旧稿中覆盖率、checksum 覆盖率、量化质量阈值、canary 公式等组成的通用放行门槛和大型 toy Python 审计器；策略阈值改为由任务风险和业务证据定义。

## 文件

- 正文：`book-23-ai-infra/chapters/57-设计一个模型仓库与发布系统.md`
- 章节契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/57-设计一个模型仓库与发布系统.md`
- 研究记录：`research/book-23-ai-infra/book23-model-registry-release-system-design-2026-12-02.md`

## 研究依据与边界

- MLflow Model Registry：ModelVersion、lineage 与可变 alias 的区别；alias 不作为历史部署身份。
- Hugging Face Model Cards：模型用途/限制/训练数据/评估说明的发现价值和证据边界。
- Safetensors 安全说明：pickle 权重反序列化风险及格式安全边界。
- SLSA Build Provenance v1.2：制品构建来源证明结构；不等同模型质量或行为安全。
- Argo Rollouts：灰度步骤、暂停、分析和中止为可配置策略；不推导通用流量阶梯。
- Kubernetes Deployment：原生 revision rollback 的对象范围有限，不能自动恢复外部模型/策略对象。
- Saga、幂等、outbox、引用感知清理和控制面故障隔离属于系统设计归纳，具体实现依工作负载选择。

## 校验

- 正文与契约的 28 个二级标题逐项一致。
- Markdown 围栏为成对结构；无旧 toy gate/demo 标记；无本地 Markdown 链接需补目标。
- `git diff --check` 对正文与契约无输出。
- 未构建、检查或编辑 PDF；未读取任何既有 progress 记录。

## 下一步

继续第23册第58章 AI Infra 可观测性平台；完成第63章、六篇指南、简介、目录与相关导航的全量复核后，再开始第24册。
