# 第23册第31章研究记录：缓存体系

核对日期：2026-12-02
范围：确认托管 prompt cache、runtime KV/prefix cache、语义响应缓存的对象、命中条件、观测与安全边界；不记录具体价格、TTL 或相似度阈值为通用结论。

## 证据与可支持主张

| 来源 | 证据类型 | 本章采用内容 | 适用边界 |
| --- | --- | --- | --- |
| [OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching) | 官方 API 文档 | Prompt cache 复用 eligible exact prefix 的 KV tensors；未命中后缀仍需处理并生成新输出；提供 cached/write token 等 usage | 命中边界、TTL、价格、最小长度和 cache key 行为按模型/API版本变化 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) | 官方 runtime 设计文档 | vLLM v1 在 KV manager 中管理 prefix block，说明复用、分配、释放、LRU 驱逐和 per-request cache salt | 仅代表文档当前的 vLLM 实现；cache salt 不是完整授权系统 |
| [vLLM KV Offloading Usage Guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) | 官方 runtime 指南 | 已完成 KV blocks 可在支持的配置中卸载到 host/其他层，并按需加载 | 设备/connector 支持范围和传输成本依版本与配置 |
| [TensorRT-LLM model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html) | 官方后端配置文档 | 提供 KV reuse 和 host memory offload 等配置入口 | 接口可用不代表任意工作负载均获益 |
| [RedisVL Semantic Cache](https://redis.io/docs/latest/develop/ai/redisvl/concepts/extensions/) | 官方产品/库文档 | 通过 query embedding 与 distance threshold 查找近似缓存，并支持 filter/TTL 概念 | 相似度不是业务语义等价性证明；具体距离单位和阈值只适用于对应配置 |
| [Redis LangCache Concepts](https://redis.io/docs/latest/develop/ai/langcache/concepts/) | 官方语义缓存说明 | 语义缓存以近似匹配换取复用机会，因此放弃精确键“命中即同请求”的保证；不同任务需要不同误命中成本 | 文档中的阈值建议和产品默认值不推广为通用标准 |

## 关键机制与边界

1. 托管 prompt caching 与 runtime prefix caching 常复用先前处理输入前缀得到的 KV 状态；provider 的 API 命名、缓存边界、隔离、保留和计费都不同。
2. 请求内 KV Cache 保存生成过程所需状态；runtime 可能在请求结束后释放，或将可复用块留在 Prefix Cache 中。
3. 语义缓存用 embedding distance/similarity 生成近似匹配。命中需要独立验证 tenant、ACL、locale、任务、数据版本、时间有效性和敏感性。
4. 完整结果缓存跳过本次模型调用，要求键覆盖完整响应上下文和授权维度；随机性和版本变化影响复用语义。
5. 权限校验必须在 cache hit 前后都由可信授权策略承担；缓存错误不能绕过权限或数据区域。
6. Cache hit rate 不是收益指标。应分层报告 request/token hit、saved work、缓存读取/写入/存储成本、延迟、质量和失效风险。
7. TTL 管理不替代权限撤销、数据删除、模型升级和知识库更新时的主动失效/purge。
8. 缓存对象、embedding、KV tensor、trace 元数据都可能敏感，需有分级、区域、加密、访问审计和保留规则。

## 明确不支持的主张

研究资料不支持通用的缓存折扣、TTL、最小 token 长度、block size、语义相似阈值或误命中率门槛。正文只说明按目标模型、provider、知识版本和业务风险实测的过程。
