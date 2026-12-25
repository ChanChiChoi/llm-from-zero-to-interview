# 第二十四册第二十三章：Prefix Caching 与 Prompt Cache 证据

## 研究问题与范围

- 检索日期：2026-12-08。
- 核验对象：vLLM v0.32.0 的 Automatic Prefix Caching、KV block 生命周期、哈希配置、指标和混合 attention 支持边界。
- 解释性材料：vLLM 工程团队发布的推理系统结构文章。
- 本记录支持 vLLM 指定版本的公开设计描述，不代表已 checkout 对应 tag、审阅该 tag 源码或运行模型与 benchmark。

## 主要发现

1. vLLM v0.32.0 文档描述的 prefix cache 使用 hash 查找已处理的 KV blocks。hash 组成可包括 parent hash、当前 block 的 token IDs 和额外 hash；文档明确只缓存 full blocks。parent hash 使后续块的键依赖前面的 prefix。文档举出的额外信息包括 LoRA ID、多模态输入 hash 和 cache salt。
2. 在 vLLM v1 的设计描述中，scheduler 先向 KV cache manager 查询已计算 blocks，再申请 slots。命中后，manager 增加引用计数，并在需要时将 block 从 free queue 移出；分配新 block 时从 free queue 取出空闲块，若它带有旧 cache hash，则移除对应映射后再复用。请求结束可令引用计数归零，但完整缓存映射可继续保留，直到该 block 被重新分配或缓存被重置。
3. 重复 prefix 可减少对应 prompt 部分的重复 prefill。vLLM 团队的解释文章通过两次使用同一长前缀的请求展示：块对齐的共享前缀可复用，前缀末尾未对齐的部分需要重新计算。该机制主要影响 prefill；具体 TTFT、吞吐或并发收益取决于负载、队列和目标部署，本文未作本地性能测试。
4. vLLM v0.32.0 metrics 文档列出 prefix cache queries/hits 相关计数及 TTFT、prefill、decode、KV usage 等指标；它还说明日志以最近一段 block query 计算命中率，并讨论 queried tokens 与缓存中命中 token 的统计。不同版本的指标名称和统计单位需按目标版本确认。
5. vLLM v0.32.0 prefix cache 文档说明可通过请求级 cache_salt 限制共享范围，salt 被加入第一块的 hash，同 salt 请求才能命中相应缓存链。文档将其用于降低共享环境中的时延侧信道风险；该机制不等于完整的认证、授权或服务隔离设计。
6. vLLM v0.32.0 的哈希选项包括 sha256、sha256_cbor、xxhash 和 xxhash_cbor。文档将 sha256 列为默认值，并指出 Pickle 序列化可能无法保证跨 Python/vLLM 版本复现；CBOR 选项提供 canonical CBOR 序列化；xxhash 系列为非加密哈希且需要可选依赖。
7. vLLM v0.32.0 的 hybrid KV cache 文档描述了按 cache group 查找并取共同命中前缀的机制，同时指出 coordinator 的支持组合有限。具体模型是否支持 prefix cache，必须核对目标 release 和模型路径，不能从普通 full-attention 流程外推。

## 来源与支持边界

| 来源 | 版本与类型 | 支持范围 | 不支持的推断 |
| --- | --- | --- | --- |
| [Automatic Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/) | vLLM v0.32.0 官方设计文档 | full block、parent hash、token IDs、extra hashes、cache salt、block pool、free queue、引用计数、touch、allocation、eviction 和多模态图片 hash | 所有 vLLM 版本、所有 runtime 或任何部署的固定行为 |
| [Metrics](https://docs.vllm.ai/en/v0.32.0/design/metrics/) | vLLM v0.32.0 官方设计文档 | prefix cache 相关计数、命中率日志口径、TTFT/prefill/decode/KV usage 指标 | 跨版本指标名和统计单位完全一致，或命中率直接代表端到端性能收益 |
| [Hybrid KV Cache Manager](https://docs.vllm.ai/en/v0.32.0/design/hybrid_kv_cache_manager/) | vLLM v0.32.0 官方设计文档 | 不同 KV cache group 的命中交集和文档说明的实现限制 | 未列出的混合模型组合均获支持 |
| [Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/) | vLLM v0.32.0 官方参数文档 | prefix-caching hash 算法选项和默认值 | 其他 release 的参数名、默认值或稳定性 |
| [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html) | vLLM 工程团队博客，2025-09-05 | 以共享长 prompt 前缀解释 prefill 复用、请求查找与 KV block 生命周期 | 非 vLLM 系统的实现细节或可外推的性能数字 |

## 检索记录

- 搜索词：vLLM v0.32 prefix caching parent hash extra hashes cache salt；vLLM prefix cache metrics queries hits TTFT；vLLM hybrid KV cache prefix caching intersection limitations；vLLM inference system anatomy prefix caching engineering blog。
- 实际阅读：上述固定版本官方设计文档、参数文档及 vLLM 团队博客正文。
- 未做：源码 checkout、运行推理、压测、跨版本差异审计和多租户安全攻击复现。
- 需要继续按目标 release 核验的事项：hybrid 模型支持路径、hash 参数和指标统计单位；具体部署的 prefix 命中收益与隔离策略。
