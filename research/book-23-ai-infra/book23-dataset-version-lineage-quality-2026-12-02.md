# 第 23 册第 37 章研究记录：数据版本、血缘与质量监控

研究日期：2026-12-02。本文记录本章新核验的技术证据和适用边界，不记录章节进度或修改历史。

## 核心发现

1. **表快照不是永久的数据集发布。** Apache Iceberg 将 snapshot 表示为表在某一时点的文件状态，可用于 time travel/rollback；snapshot expiration 会从 metadata 中移除快照，相关数据文件在不再被保留快照引用后可清理。因此，逻辑 dataset release 必须另行记录其配方、实际输入/输出清单、权限和质量证据，并制定表/对象保留策略。[Apache Iceberg specification](https://iceberg.apache.org/spec/)、[Iceberg maintenance](https://iceberg.apache.org/docs/latest/maintenance/)
2. **处理运行和数据实体需要分开建模。** W3C PROV 以 Entity、Activity、Agent 表达来源，并用 `used`、`wasGeneratedBy`、`wasDerivedFrom` 等关系把输入、处理活动和输出关联起来。OpenLineage 用 Job、Run、Dataset 及 facets 表达作业定义、某次执行和输入/输出数据；Dataset 静态元数据与该次 run 的分区/版本信息也有不同位置。[W3C PROV-DM](https://www.w3.org/TR/prov-dm/)、[OpenLineage object model](https://openlineage.io/docs/spec/object-model/)
3. **血缘不能从一个 run 的输入/输出列表盲目推导完全连接。** OpenLineage 1.55.0 的 Lineage Job Facet 支持描述每个 target 的真实 source 集合，避免将所有输入和所有输出假设为互相依赖的笛卡尔积。血缘系统还应保留 run identity、版本/分区范围和证据来源；声明、静态推断、运行时采集的可信程度并不相同。[OpenLineage Lineage Job Facet](https://openlineage.io/docs/spec/facets/job-facets/lineage/)
4. **质量断言、观察到的指标和异常检测是不同层次。** OpenLineage 的 Data Quality Assertions Facet 可把 assertion 类型、通过状态、目标列及 observed/expected 值附着到被检查 dataset。Great Expectations 的 Checkpoint 将 Validation Definition 执行结果传递给配置的 Actions 并返回验证结果，说明检查结果可以成为流水线事件；最终阻断、隔离或放行策略仍由平台定义。[OpenLineage data quality assertions](https://openlineage.io/docs/spec/facets/dataset-facets/data_quality_assertions/)、[Great Expectations: Run a Checkpoint](https://docs.greatexpectations.io/docs/core/trigger_actions_based_on_results/run_a_checkpoint/)
5. **schema validation、drift 和 training-serving skew 是不同检查。** TensorFlow Data Validation（TFDV）通过 schema 检查有效性，比较时间序列统计识别 drift，并单独处理 training/serving skew。官方文档指出自动推断的 schema 是初始建议，需用户审阅；drift 阈值需要领域知识和迭代校准。因此，自动异常不是错误裁决，也没有跨语料通用的漂移阈值。[TFDV guide](https://www.tensorflow.org/tfx/guide/tfdv)、[Caveness et al., TensorFlow Data Validation, SIGMOD 2020](https://research.google/pubs/tensorflow-data-validation-data-analysis-and-validation-in-continuous-ml-pipelines/)
6. **高规模 lineage 依赖跨系统信号，而非手绘图。** Meta 的公开工程实践描述了静态代码分析、运行时 instrumentation、输入/输出匹配、SQL/config 解析和训练配置解析等信号；静态分析可能包含未执行路径，匹配也可能无法覆盖变换，因而需对可信度、覆盖率和盲区做持续测量。该文反映一家大型公司的实现经验，不构成所有平台必须采用同样技术的证明。[Meta: How Meta discovers data flows via lineage at scale](https://engineering.fb.com/2025/01/22/security/how-meta-discovers-data-flows-via-lineage-at-scale/)
7. **GenAI 训练数据治理同样需要跨层关联。** Meta 的 2025 年工程文章描述通过 web/RPC、logger、warehouse、training manifest 和 checkpoint 等边界收集 lineage，并将训练数据资产连接到模型；这说明数据授权核查可能需要跨数据平台、训练平台和模型资产，但具体隐私控制架构属于该组织的实现。[Meta: Scaling Privacy Infrastructure for GenAI Product Innovation](https://engineering.fb.com/2025/10/23/security/scaling-privacy-infrastructure-for-genai-product-innovation/)

## 适用边界

- Iceberg snapshot 是湖表格式的表状态版本，不自动等于训练 dataset release、授权证明或数据备份；snapshot 可过期，文件/对象也需符合相应保留策略。其他表格式、catalog 和计算引擎行为需按实际版本核对。
- PROV 是通用 provenance 数据模型，OpenLineage 是工程事件/对象模型；二者不会自动采集所有 I/O，也不替代数据目录、底层存储、访问控制或删除审批。
- lineage 可能来自配置声明、SQL/代码静态分析、运行时观测和内容匹配。它们覆盖范围和误报/漏报不同；无法证明已观测的边就是全部实际数据流。字段级/样本级追踪有额外成本与隐私风险。
- quality assertion 的 pass/fail 依赖数据批次、采样/分母、规则版本和阈值；单次通过不能证明语义质量或无污染。漂移信号须结合同源/切片、样本量、基线窗口和业务配方解释。
- exact/near-duplicate 检测、benchmark contamination 识别和隐私扫描有各自证据边界；没发现匹配不能推出没有泄漏或合规风险。
- 不可变版本身份应与数据保留/删除要求共同设计。数据因授权撤回或政策需要删除时，lineage 用于识别影响范围；是否清理缓存、副本、重新训练、撤回模型或保留受限审计证据，仍依组织政策和适用要求决策。
