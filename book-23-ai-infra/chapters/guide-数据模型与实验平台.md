# 第五章：数据、模型与实验平台

数据平台、模型仓库和实验追踪共同维护一条可检查的证据链：输入数据和配置如何产生模型、评估结果、发布版本与线上观察。平台的价值不是保存更多指标，而是让结论可以复算、比较、解释并按权限追溯。

## 5.1 先定义实验平台中的对象

至少区分 DatasetSnapshot、ModelArtifact、Prompt/Template、Retriever/Index、ToolSchema、EvaluationSuite、Run、SampleResult 和 Release。每个对象要有唯一 revision、owner、创建时间、状态、权限范围和依赖关系。

一条常见链路是：

~~~text
dataset snapshot -> training run -> model artifact
                 -> evaluation run -> release -> production observation
~~~

训练、评估、部署和线上观察有各自生命周期，不能只用一个 experiment id 或模型文件名代替。

## 5.2 数据版本与 point-in-time 语义

数据快照要说明来源、采集时间、schema、过滤/去重/标注规则、split、权限/许可、样本范围和 manifest checksum。数据文件路径不是数据版本；latest 只能作 UI 别名，运行时应解析为确定快照。

在线特征、知识库或检索索引还要保留读取时点与版本语义，避免训练或评估混入未来数据。对撤回或删除请求，血缘应能列出关联 dataset、embedding、index、模型训练与评估产物；可追踪影响范围不等于已实现模型级遗忘。

## 5.3 血缘图说明谁消费了什么

血缘既要支持从模型回溯训练与评估输入，也要支持从数据源查询下游产物。记录边类型、运行版本、时间、输入/输出和权限范围，避免将“文件链接”误当完整 lineage。

OpenLineage 的对象模型区分 Job（定义的工作）、Run（一次执行）和 Dataset，并支持运行态状态事件及设计态元数据事件。它可作为 pipeline 血缘建模参考，但不能覆盖所有模型、权限或删除语义。[OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)

## 5.4 模型仓库管理执行契约

一个模型发布对象可能包含权重、config、tokenizer、chat template、adapter、量化产物、推理 runtime 兼容要求、安全审批和评估报告。缺少 tokenizer/template revision 时，即使权重相同，实际输入和行为也可能不同。

发布状态可区分 candidate、validated、staged、production、deprecated 和 revoked。每次迁移保存 actor、策略、检查报告与回滚目标。模型能加载并不等于任务质量、协议或权限验收通过。

## 5.5 运行记录要冻结变化变量

Run 记录代码、数据、模型、配置、镜像、硬件/软件环境、随机种子、评估器和产物。实验变更要有假设、控制变量、对照组、主要指标、护栏指标和停止条件；多个变量同时变化时，只能说明整套方案的结果变化，不能据此识别单个组件的因果效果。

MLflow Tracking 将运行组织为 experiment 与 run，并记录参数、metrics 和 artifacts；Model Registry 可关联模型来源 run 与版本。它是具体实现示例，选择其它系统时仍需明确本地实体、权限和保留策略。[MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking)；[MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)

## 5.6 样本级证据与指标分母

聚合分数应能回到样本或受控样本引用。评估 run 保存计划样本、启动/成功/失败/跳过数、重试、错误类型、输入与模型版本、harness/judge revision、输出引用、人工复核状态和最终指标分母。

失败样本、超时和缺失标签的处理规则必须事先写明。比例指标至少保留正确数与有效样本数；对 paired comparison 保留同一 sample id 在 baseline 与 candidate 下的结果。指标还应按长度、语言、任务、租户和风险切片，避免样本组成改变造成平均值假象。

## 5.7 评估不确定性与复核

对随机生成、抽样和人工评分，要记录重复次数、评分规范、仲裁、随机参数和汇总方法。置信区间或显著性方法需要匹配样本独立性与指标分布；不能把一个固定公式机械套在所有评估上。

如果评估器、prompt、数据清理、后处理或 judge revision 发生变化，要能用相同样本重跑或保留新旧结果对照。分数只有附带基线、数据范围和评估方法时才可解释。

## 5.8 Embedding、检索索引与知识版本

向量及检索结果需关联源文档、chunker、embedding model revision、维度/归一化、索引版本、metadata filter、构建时间和权限域。模型或分块策略变化时，旧向量能否与新向量比较要经实现验证。

RAG 回归应保留检索候选、排序、权限过滤与 source version。线上回答引用错误时，平台需要辨认是数据新旧、索引、过滤、模型还是评估器改变，而不只是看最终文本。

## 5.9 隐私、访问与删除

prompt、检索内容、标注、输出和 trace 可能含个人或商业敏感数据。用最小权限、字段脱敏、用途限制、retention、访问审计和删除流程管理。hash 有助于稳定关联，但不能自动使内容匿名，也不能代替受控原文存储。

按数据来源查到下游模型、embedding、评估报告和缓存后，还要由产品与合规责任人确定实际删除、替换、保留或风险说明。血缘解决“受影响范围可见”，不自动解决模型 unlearning 或法规义务。

## 5.10 Candidate 到 production 的验收

发布前对齐 lineage、质量、样本切片、安全/隐私、协议、资源容量、成本、人工审批和回滚准备。每项 gate 绑定 release revision 与证据报告；有缺项时应阻断、限制流量或进入人工审核。

线上反馈可转成脱敏 bad case 和回归样本，但要遵循权限与保留策略。新版本发布后留存线上错误、工具动作和 incident 与 release id 的关系，回滚也不能抹去已经产生的执行证据。

## 5.11 Worked example：线上引用支持率回退

某新版本的引用支持率比基线低。先固定同一评估样本与统计规则，再沿 release 找到模型、tokenizer/template、prompt、embedding、索引、权限过滤和 judge 版本。按租户、语言、文档时间和问题类型切片，查看检索 source 与模型输出的变化。

如果索引更新时间或过滤策略发生变化，先验证这些差异，而不是立即归因到模型权重。修复后用原样本、坏例和安全样本重跑，并在小流量观察回归切片，再决定扩大、回滚或继续调查。

## 5.12 练习与来源边界

练习：画出从生产 release 回到 dataset snapshot 的 lineage；为一次评估定义可复算分母；设计对一个撤回数据源的影响查询；比较两个 prompt 版本时列出固定变量、主要指标和质量护栏。

- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)定义 Job、Run、Dataset 与相关事件/元数据概念；不规定本地模型注册和访问政策。
- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking)及[Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)展示 run、artifact、model lineage 和 versioning 的一种实现；接口与能力以对应版本为准。

本章侧重平台数据模型与证据链，不替代第七册的完整评估统计方法或第九册的数据工程。专题实现见本册[第36–43章](../目录.md)。
