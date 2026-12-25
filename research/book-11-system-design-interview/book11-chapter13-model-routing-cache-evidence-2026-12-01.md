# 模型路由与缓存：研究和实现证据

**核验日期：** 2026-12-01  
**范围：** 请求级模型路由、语义缓存、prefix/KV 复用、多租户缓存边界与推理引擎当前文档。记录来源支持的事实和外推限制。

## Dynamic LLM Routers are Often Misguided

- **来源与版本：** Sam Wang 等，*Dynamic LLM Routers are Often Misguided*，arXiv:2610.02762，v1 提交于 2026-10-02；[论文页](https://arxiv.org/abs/2610.02762)。
- **本轮核验：** 论文摘要、§§3—7、limitations 与 dataset appendix。
- **来源支持：** 作者在 17 个 benchmark、8 类任务上使用 800 条 evaluation 样本，比较 6 个商业路由器的 14 种设置，并建立匹配成本的两模型随机路由基线。论文指出多数设置没有超过该基线；正文对训练集适配的 vLLM Semantic Router 有例外说明。作者也指出其评测是单轮请求，每个 query 只采样一次，任务完全来自 benchmark，模型和数据源组合具有特定边界。
- **边界：** 该预印本不证明所有生产路由器无效，也不代表中文企业流量、多轮会话或专用模型池。适合支持的实践点是：路由器上线前要和简单的匹配成本基线比较，并按任务来源、难度、长度、延迟和工具需求切片。
- **证据等级：** arXiv 预印本；作者实验结果及其论文定义的评估协议。

## vCache：Verified Semantic Prompt Caching

- **来源与版本：** ICLR 2026 conference paper，*vCache: Verified Semantic Prompt Caching*；[会议论文页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9559cd2116de7a8f5672eac3fcd232cc-Abstract-Conference.html)，[论文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/9559cd2116de7a8f5672eac3fcd232cc-Paper-Conference.pdf)。
- **本轮核验：** 会议论文摘要、方法与实验章节。
- **来源支持：** 论文提出为每个缓存 embedding 学习独立动态阈值，并由用户指定可接受错误率上限；实验覆盖三个 embedding 模型、两个 LLM 和五个数据集，报告相对静态阈值 baseline 的命中率与错误率改进。
- **边界：** 论文结果受其数据集、反馈标签、模型、embedding 与误差定义限制。可用于说明“语义相似度阈值需要按错误代价评估”，不能当作企业合同问答可直接采用的错误保证。
- **证据等级：** 同行评审的 ICLR 2026 论文；支持其方法和实验协议，不证明其他部署效果。

## Surplus：语义缓存错误预算预印本

- **来源与版本：** Hanshuai Cui 等，*Semantic Caches for LLM Web Services Leave Their Error Budget Unspent*，arXiv:2611.02498v1，2026-11-02 提交；[论文页](https://arxiv.org/abs/2611.02498)。
- **本轮核验：** arXiv 摘要与提交版本日期。
- **来源支持：** 论文用跨 paraphrase cluster 的风险分数、来自模型调用的反馈标签和错误账本动态分配语义缓存的错误预算。作者报告该方法在五个查询流的选定测试单元中达到预设 δ，并在特定 vLLM 测试床最高负载点报告平均延迟降低 31.59%，对照 vCache 为 23.67%。
- **边界：** 这是新近预印本；δ 相对于论文反馈标签定义。数字绑定所选数据流和 vLLM 测试床，不能外推为真实用户错误率、生产 SLA 或合同数据的复用安全保证。
- **证据等级：** arXiv 预印本；仅支持作者报告的实验设置与结果。

## vLLM Automatic Prefix Caching

- **来源与版本：** vLLM 官方文档，Automatic Prefix Caching；[当前文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)，本轮页面日期为 2026-11-26。
- **本轮核验：** 功能介绍、缓存命中条件、工作负载、指标和限制。
- **来源支持：** APC 复用 token 完全匹配前缀对应的 KV 状态，使下一请求跳过重复 prefill；文档说明只有最长的匹配前缀块可复用，早期 token 不同会导致后续块重算。它主要降低 prefill 处理时间，不缩短新输出 token 的 decode 计算；页面提供按 cached token hits / prefix queries 统计的测量方式。
- **边界：** 这是特定推理引擎当前实现文档。不同模型、硬件、block 配置和负载的收益需本地压测；不能从命中率直接推出端到端 p95 改善。
- **证据等级：** vLLM 官方实现文档。

## vLLM Security：多租户与 cache_salt

- **来源与版本：** vLLM 官方 Security 文档；[当前稳定文档](https://docs.vllm.ai/en/stable/usage/security/)，页面日期为 2026-10-30。
- **本轮核验：** Multi-Tenant Deployments、Prefix Cache Timing Side-Channel Mitigation 和 cache_salt 指引。
- **来源支持：** 文档明确说明共享同一个 server process 的租户并不相互隔离，调度和缓存会被共同使用；cache_salt 可隔离特定 prefix-cache 复用范围以降低时序侧信道，但不是租户隔离边界。需要强租户隔离时，文档建议在部署架构落实独立实例或经身份验证、按租户管理缓存标识的网关。盐值应当不可预测，粒度越细也会减少共享命中。
- **边界：** 这些是 vLLM 当前文档中的实现和建议，不能假设其他推理引擎完全相同。单独加入一个盐值不能替代身份认证、ACL 或部署级隔离。
- **证据等级：** vLLM 官方安全文档；其中对时序侧信道的量化引自相关研究。

## SGLang HiCache

- **来源与版本：** SGLang 官方文档，HiCache Best Practices；[当前页面](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)。
- **本轮核验：** HiCache tier scope 和 core parameter 摘要。
- **来源支持：** 文档描述 GPU、host memory 和可配置 storage backend 的层级缓存；页面指出 L1/L2 属于单个 inference instance，跨实例共享依赖配置合适的 L3 storage backend。host pool 容量和访问路径会影响 storage hit 是否能被接回执行。
- **边界：** 这是 SGLang 的具体架构和当前文档，不应外推到所有引擎，也不证明增加层级一定降低端到端延迟。应在目标模型、硬件与工作负载上测缓存层迁移成本和尾延迟。
- **证据等级：** SGLang 官方实现文档。

## 基础路由方法、HTTP 缓存与观测入口

- **FrugalGPT：** [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)摘要讨论 prompt adaptation、模型近似和级联三类成本策略。摘要中的节省比例属于其论文实验设置，不应直接当作砚桥收益。
- **RouteLLM：** [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)提出利用偏好数据训练强/弱模型间的路由器；其评测数据与模型组合不等于企业合同任务。
- **RouterBench：** [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)提供多模型路由评估框架和大量模型推理结果，支持把候选质量与成本放进统一评测；它不是任何特定公司的线上结果。
- **HTTP 缓存协议：** [RFC 9111](https://www.rfc-editor.org/rfc/rfc9111)是 HTTP caching 标准；[RFC 5861](https://www.rfc-editor.org/rfc/rfc5861)为 stale response 控制扩展的信息性 RFC。它们不定义 LLM 缓存的租户权限、模型版本或证据依赖。
- **OpenTelemetry：** [官方文档](https://opentelemetry.io/docs/)列出 traces、metrics、logs 等观测信号；它提供跨服务观测入口，不替应用定义敏感字段和保留策略。
- **本轮核验：** 上述论文的 arXiv 摘要、RFC Editor 状态与 OpenTelemetry 文档导航。
- **证据等级：** 研究论文摘要、IETF 文档和官方项目文档；只支持所述范围与用途。

## 面向本章的工程结论及边界

结构化请求契约、先做硬约束筛选、再比较质量/延迟/成本、把 response、retrieval、embedding 和 prefix/KV cache 的复用对象分开、对权限与版本做命中前校验，均是面向本章案例的工程设计。外部论文和引擎文档提供设计依据及注意事项，但不能替砚桥定义真实成本、服务目标、质量下限、租户范围或错误预算；这些必须通过本系统的固定回归集、shadow 流量、业务最终状态和压测确定。
