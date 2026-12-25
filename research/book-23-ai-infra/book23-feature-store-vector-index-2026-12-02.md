# 第23册第42章研究记录：Feature Store 与向量索引基础设施

- 检索日期：2026-12-02
- 任务范围：正文机制、实现语义与教学组织；聚焦 Feature Store 的历史/在线读取和时间正确性、embedding 记录与索引的区别、ANN 机制、过滤/生命周期/权限与迁移。
- 读者：已理解训练和推理基本流程、需要建立 AI Infra 与平台工程视角的算法/ML 工程师。
- 研究方式：联网检索论文、官方文档、公开教材/教程及课程 tutorial；对时效性实现细节使用当前官方文档并限定到产品实现。
- 证据边界：未进行本地检索性能实验；下述所有性能取舍为机制解释或来源明确限定的产品文档事实，不是本书本地测量或通用服务承诺。

## 研究结论与正文映射

| 主题 | 核验结论 | 正文采用方式与边界 |
| --- | --- | --- |
| Feature Store 职责 | Feast 当前文档分别描述历史特征读取、训练数据生成、离线批处理与在线低延迟读取；离线存储可由已有数据仓库承载，在线侧通过物化将数据装入服务存储。某些实现的在线层只保留每实体最新值。 | 42.2–42.3 把 Feature Store 解释为逻辑接口/数据路径，注明具体产品的对象、物化及历史保留语义不同。 |
| 时间正确性与回填 | Feast 的 point-in-time join 默认以事件时间限制历史行；如果配置 created timestamp，可以进一步过滤创建时间不晚于样本时间。文档指出不是所有 offline store 都支持该选项，空创建时间行也会被排除。TTL 相对每行样本时间而非查询运行时间。 | 42.4 区分事件发生时间与可用时间；回填数据的旧事件时间不能证明它当时已可服务。Feast 特定行为只作实现示例，不作为通用默认。 |
| Training-Serving Skew | 共享定义可减少重复实现，但不能消除新鲜度、缺失默认值、窗口/时区语义、回填、数据版本及在线物化延迟差异。教学资料给出的分时点对照有助于解释为何“相同特征名”不意味着“同一观测”。 | 42.5 从可检验差异来源组织正文；不设通用 skew 比率或零误差验收门槛。 |
| HNSW | 原始论文说明 HNSW 通过具有随机层级的多层邻接图导航；上层稀疏、下层更密，查询从上层入口开始逐层下行。实现参数影响图连接、构建候选和查询候选规模；实现行为与参数命名存在差异。 | 42.9 用多层导航和候选集合讲清构建及查询过程；参数解释只讲机制，不给通用调优值。SIGMOD’24 vector DB tutorial 作为结构直觉和代价比较的教学材料。 |
| IVF 与 PQ | Faiss 文档描述 IVF 先把向量分配到粗分区，再在查询时探测若干倒排列表；PQ 把向量切分子空间、各自量化并以短码估算距离。PQ 的距离误差会影响排序，IVF-PQ 将分区候选缩减与向量压缩组合。 | 42.10–42.11 以有序步骤说明两种机制的组合边界；不声称某种索引普遍更快或更好。 |
| ANN 基线与过滤 | Faiss 把 Flat 作为精确结果基线，并指出 ANN 选型需结合搜索次数、精确性和内存；Milvus 文档展示标准过滤与迭代过滤执行阶段不同，过滤表达式复杂度可能改变延迟。 | 42.8、42.12、42.17 将“近邻召回”和“业务相关性”分开，用过滤后精确基线评估 recall；产品过滤执行语义须核具体版本。 |
| 更新/删除/切换 | Milvus 官方文档中 upsert 的 override 模式把插入与删除组合，collection alias 可用于以稳定名称访问集合；这些是具体产品语义，不代表所有索引支持原位删除或统一原子切换。 | 42.13–42.15 区分记录状态、索引可见性、逻辑删除与清理，并将影子构建/切换作为通用发布模式，要求验证后端实际一致性语义。 |
| Embedding 隐私 | Morris 等人在 EMNLP 2023 的特定评测中使用迭代生成/重嵌入恢复文本；论文报告其设置下恢复 32-token 样本的准确结果，并从临床笔记 embedding 中恢复个人姓名。该结果依赖模型、攻击者和样本条件。 | 42.18 只据此否定“embedding 天然匿名”的假设，不外推所有模型或数据都可完整反演。 |

## 来源

1. Feast, “Feature retrieval”（动态官方文档，检索于 2026-12-02）：https://docs.feast.dev/getting-started/concepts/feature-retrieval
2. Feast, “Offline store”（动态官方文档，检索于 2026-12-02）：https://docs.feast.dev/getting-started/components/offline-store
3. Feast, “Online store”（动态官方文档，检索于 2026-12-02）：https://docs.feast.dev/getting-started/components/online-store
4. Feast, “Point-in-time joins”（官方仓库文档，master 分支，检索于 2026-12-02）：https://github.com/feast-dev/feast/blob/master/docs/getting-started/concepts/point-in-time-joins.md
5. Malkov & Yashunin, “Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs,” arXiv:1603.09320：https://arxiv.org/abs/1603.09320
6. Tsinghua University Database Group, “Vector Databases and Search Algorithms,” SIGMOD 2024 tutorial, HNSW and graph-based index sections：https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/vdbms-tutorial-clean.pdf
7. NMSLIB, hnswlib algorithm parameters（项目文档，master 分支，检索于 2026-12-02）：https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md
8. Meta/Faiss, “Faiss indexes”（项目文档，检索于 2026-12-02）：https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
9. Meta/Faiss, “Guidelines to choose an index”（项目文档；页面记录 2026-10-01 更新，检索于 2026-12-02）：https://github.com/facebookresearch/faiss/wiki/guidelines-to-choose-an-index
10. Jégou, Douze & Schmid, “Product Quantization for Nearest Neighbor Search,” IEEE TPAMI 33(1), 2011, DOI: 10.1109/TPAMI.2010.57; HAL open-access deposit：https://inria.hal.science/inria-00514462v2
11. Zhang et al., “19.4 Sparse, Dense and Approximate Retrieval,” Dive into Deep Learning（公开教材章节，检索于 2026-12-02）：https://d2l.ai/chapter_lm-encoders/retrieval.html
12. Chris McCormick, “Product Quantizers for k-NN Tutorial Part 1”（教学教程，检索于 2026-12-02）：https://mccormickml.com/2017/10/13/product-quantizer-tutorial-part-1/
13. Milvus, “Filtered Search”（官方产品文档，动态页面，检索于 2026-12-02）：https://milvus.io/docs/filtered-search.md
14. Milvus, “Upsert Entities”（官方产品文档，动态页面，检索于 2026-12-02）：https://milvus.io/docs/upsert-entities.md
15. Milvus, “Collection Explained”（官方产品文档，动态页面，检索于 2026-12-02）：https://milvus.io/docs/manage-collections.md
16. Morris et al., “Text Embeddings Reveal (Almost) As Much As Text,” EMNLP 2023：https://aclanthology.org/2023.emnlp-main.765/

## 未覆盖与待核边界

- 未对任何数据库版本执行基准；延迟、吞吐、召回、建索引时间和成本须按目标模型、硬件、语料、过滤分布和查询负载实测。
- 具体产品的版本兼容、删除物理清理、别名原子性、读写一致性、在线特征 TTL 和实时计算行为变化较快；正文不写成跨产品保证，使用产品时按部署版本复核。
- Embedding 反演研究证明特定威胁模型下存在隐私风险，不证明任意向量均可恢复文本；正文保留此条件。
