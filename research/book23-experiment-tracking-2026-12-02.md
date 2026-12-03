# 第 23 册第 40 章研究记录：Experiment Tracking

研究日期：2026-12-02。本文记录实验追踪相关资料、可支持的结论及其边界；不记录章节进度或编辑过程。

## 核心发现

1. **Run 与 Experiment 是常见的组织层次，但实现的数据模型会演进。** MLflow Tracking 将 Run 描述为一次代码执行，记录其元数据和产物；Experiment 用于组织相关的 Runs。当前 Tracking API 提供参数、指标、输入数据和 tags 等记录接口；MLflow 3 还把 logged model 作为有自身 metadata/artifact 的对象管理。因此正文采用“Experiment 组织研究、Run 表示执行”的概念模型，不宣称所有模型产物必须嵌套在 Run 内。[MLflow Tracking](https://mlflow.org/docs/latest/tracking/)、[MLflow Tracking API](https://mlflow.org/docs/latest/tracking/tracking-api/)
2. **参数和指标的写入语义可能不同。** MLflow REST API 将 parameter 描述为 run 下的键值配置且其传统接口只记录一次；metric 则包含值和时间戳，可重复记录，也可带 step、dataset name/digest 等上下文。这足以说明配置快照与时间序列观测用途不同；正文不把 MLflow 限制说成所有平台都必须遵循的限制。[MLflow REST API](https://mlflow.org/docs/latest/api_reference/rest-api.html)
3. **训练曲线需要明确 step 与展示方式。** TensorBoard 文档通过 epoch/step 写入 scalar，并可比较多个 run；其 UI 的 smoothing 设置会改变图形平滑显示。因此观测数据与可视化变换应区分，图上的平滑曲线不是原始测量值。[TensorBoard Scalars](https://www.tensorflow.org/tensorboard/scalars_and_keras)
4. **实验管理有不同的版本化路径。** DVC Experiments 以当前 Git HEAD 为 parent/baseline，为工作区变化创建自定义 Git refs，并可记录/比较参数、指标、绘图和 pipeline 结果。它说明实验状态可以和代码/数据工作区变化联动，但 DVC 的本地保存、共享和跟踪范围不等于所有 tracking server 的模式。[DVC Experiments Overview](https://doc.dvc.org/user-guide/experiment-management)
5. **追踪不能承诺跨环境逐位复现。** PyTorch 文档明确指出结果不保证跨 PyTorch release、commit、平台以及 CPU/GPU 完全复现；固定随机种子只能减少部分随机来源，确定性设置也会影响性能且需要具体框架/算子支持。正文要求记录环境、版本和随机条件，但把逐位一致视为需在目标栈上另行验证的目标。[PyTorch Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
6. **运行血缘和模型实验追踪可互补。** OpenLineage 把 Job 视为消费/产生 Dataset 的工作定义，把 Run 视为 Job 的一次执行，并由运行事件关联输入/输出数据集；它适合说明跨平台 lineage 事件，不取代 tracking 产品里的模型参数、指标、样本或实验笔记。[OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)
7. **Run metadata 与大体积 artifact 可分离管理。** MLflow 将参数、指标等 Run metadata 放在 backend store，将权重、图像和数据文件等较大内容放在 artifact store。正文把这作为一种架构实例，并将 artifact 内容身份和生命周期留给第39章。[MLflow Backend Stores](https://mlflow.org/docs/latest/tracking/backend-stores/)、[MLflow Artifact Stores](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/)

## 适用边界

- MLflow、TensorBoard、DVC 和 OpenLineage 是官方产品或规范示例；API 字段、数据类型、Run 状态、存储和搜索语义可能变化，正文只归纳职责。
- 可比较不等于只要曲线对齐。还需检查指标定义/聚合、评估数据、模型、prompt、judge/runtime 和采样口径；第41章负责评估方法与统计有效性。
- 代码 commit、依赖、镜像、数据 revision 和参数记录能支持定位与重放，但不能消除非确定性计算、外部依赖变化或访问权限变化。
- 样本级日志和生成结果可能含敏感数据；记录原文、预测或 reference 的必要性与保留期必须按数据分类和授权确定，不应追求无条件全量保存。
- 成本可能来自计量值、预算折算或账单分摊；除非明确来源与计价规则，报告值不应被表述为精确账单。
- Run 和 artifact 有互相引用关系，但 Run store 不应被当成对象内容存储的替代品；通用 artifact 身份、校验、生命周期和清理策略见第39章。
