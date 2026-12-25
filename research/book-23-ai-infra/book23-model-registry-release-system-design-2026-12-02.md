# 第 23 册第 57 章研究记录：模型仓库与发布系统设计

研究日期：2026-12-02。本文记录本次为模型仓库与发布系统设计核验的规范、官方文档和适用边界，不记录章节修改日志或进度。

## 核心发现

1. **模型版本身份与 alias 是不同对象。** MLflow Model Registry 分别描述 Registered Model、Model Version、lineage 和 alias。alias 是可变命名引用，可以重新指向另一个具体版本；因此发布和审计记录应保存 alias 解析后的固定版本和 artifact 身份。MLflow 是具体实现参考，不是所有模型仓库的统一 API 规范。[MLflow Model Registry](https://mlflow.org/docs/latest/registry/)
2. **模型卡是说明和发现材料。** Hugging Face Model Cards 支持 Markdown 与 metadata，可记述用途、限制、数据、训练信息和评估结果。卡片本身不验证文件完整、runtime 兼容、业务许可适用性或组织审批。[Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards)
3. **safetensors 缩小了 pickle 权重反序列化的特定风险。** Hugging Face safetensors 安全说明建议优先使用 safetensors，并固定下载仓库的 revision；它不能保证配置、自定义代码、依赖、来源或模型行为安全。[Safetensors Security](https://github.com/safetensors/safetensors/blob/main/SECURITY.md)
4. **SLSA Build Provenance 关注 artifact 的构建来源。** v1.2 规范将 subject digest、build definition、依赖和 builder 等关联到 provenance；它说明 artifact 如何产生，可支持下游核验和重建。该来源证明不等同于模型质量、行为安全、许可审查或训练数据治理证明。模型训练平台能否满足其 builder 信任假设需要单独判断。[SLSA Build Provenance v1.2](https://slsa.dev/spec/v1.2/build-provenance)
5. **Canary 步骤和分析条件由发布策略配置。** Argo Rollouts 文档描述 setWeight、pause、analysis 以及失败后 abort 等可配置行为；其示例不能推出适用于所有模型或业务的固定流量阶梯和指标阈值。[Argo Rollouts Canary](https://argoproj.github.io/argo-rollouts/features/canary/)、[Argo Rollouts Analysis](https://argoproj.github.io/argo-rollouts/features/analysis/)
6. **Kubernetes Deployment rollback 的对象范围有限。** Deployment 修订回滚针对工作负载模板版本，不会自动恢复注册表 alias、模型权重、prompt、路由或其他外部状态。因此跨系统模型发布要由上层控制器固定 Release 并协调恢复。[Kubernetes Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)

## 工程归纳与边界

- 将 ModelVersion、ArtifactSet、Evidence、Release、Rollout/Deployment、Alias 和 AuditEvent 分开，是为了避免同一状态字段混合资产生命周期与环境部署状态；这是系统设计归纳，不是某个产品规定的标准对象模式。
- digest 用于识别/比较内容，签名用于验证被签署的声明和身份，二者都不能单独判断 artifact 是否安全、许可是否适用或评估是否充分。
- 以上传会话、完成标记、幂等 API、outbox、saga 和 reconciliation 处理元数据数据库与对象存储/部署平台之间的部分失败，是一种常见跨系统控制面设计；具体实现可以不同。
- 评估证据必须绑定确切模型与数据/策略版本；何时重跑、过期多久、质量门槛和是否人工审批取决于业务风险和证据适用条件。
- Release Manifest 的固定字段、环境覆盖策略、模型保留期限、跨区一致性、SLO、canary 权重/时长、自动 abort 和回滚 RTO 都不能从上述项目文档推出通用值。
- 发布控制面故障时已有推理服务继续使用已解析模型版本，是本章架构目标；需要依赖本地/区域缓存、可读取制品、服务启动/扩缩容路径和平台故障隔离，不能视作无条件保证。
