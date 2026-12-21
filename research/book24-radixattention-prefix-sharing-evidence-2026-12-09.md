# RadixAttention 与 Prefix Sharing：研究证据与版本边界

检索日期：2026-12-09  
目标章节：`book-24-llm-inference-engine/chapters/28-radixattention与prefix-sharing.md`  
证据范围：SGLang Radix cache 的前缀匹配、KV 复用、granularity、淘汰与 session 行为；和 vLLM Automatic Prefix Caching 的当前官方口径对照。

## 核心结论

1. SGLang 论文把 RadixAttention 作为 Runtime 中的 KV cache reuse 优化，面向多次生成、并行控制、结构化输入输出等复杂 LLM 程序。论文实验结果限定在论文报告的负载、硬件与模型，不能直接当线上性能保证。
2. Radix tree 是管理共享 token 前缀的一种运行时数据结构。当前 SGLang 文档说明，前缀 cache 匹配粒度受 `page_size` 约束：`page_size=1` 可 token 级匹配；更大页面通常只能复用完整 page。具体可用粒度还受 attention backend 与 KV cache 布局支持影响。
3. 当前 SGLang 主分支 `RadixKey` 除 token IDs 外还含有命名空间/媒体身份相关信息，并在匹配时做 page alignment。由此不能把 cache 命中简单说成“文字语义相同”或把所有部署概括为 token-by-token 任意切分。
4. 当前官方淘汰文档说明，淘汰只考虑 KV 存在、未被 in-flight request 锁定且没有仍持有 KV 的子节点遮蔽的可回收叶子。默认策略为 LRU；官方还列出其他策略。会话感知引用是软保护，内存压力足够大时仍可被淘汰。
5. 当前 vLLM APC 文档称它复用 prompt 开头已缓存的最长完整 block 序列。它与 SGLang Radix cache 都是自动 KV prefix reuse；可比较实现结构和匹配粒度，不应把 vLLM 描述成“只能完整 prompt 命中”或把 SGLang 描述为无条件更快。

## 来源与证据

| 来源 | 证据等级 | 支持内容 | 限制 |
|---|---|---|---|
| [NeurIPS 2024 SGLang 论文记录](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html) | A：同行评审会议论文 | SGLang 由 frontend language 和 runtime 组成；RadixAttention 用于 KV cache reuse；研究工作针对复杂 LLM programs | 报告的最高加速比只代表论文所列实验，不是对线上通用负载的承诺 |
| [SGLang Attention Backend 文档](https://docs.sglang.io/docs/advanced_features/attention_backend.md) | A：项目官方滚动文档 | 当前文档说明 page size 决定 KV block 的 token 粒度；prefix cache 至少需要完整 page；65 token 配 page size 64 时只匹配 64；`page_size=1` 提供 token-level reuse；backend 支持矩阵说明平台限制 | 当前页面会变化；某个模型/硬件/backend 的可用 page size 要按目标版本支持矩阵确认 |
| [SGLang Radix cache 当前源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) | A：项目官方主分支源码 | 当前实现用 `RadixKey` 表达 token IDs、额外 namespace/cache salt、media identity；匹配对齐 page size，并在公共前缀处切分节点 | 主分支代码持续变化；它是实现样本，不是跨版本的 API 合同 |
| [Radix cache eviction policies 文档](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md) | A：项目官方滚动文档 | 当前淘汰候选是 evictable leaves；需 KV 存在、未锁定且不被仍有效子节点遮蔽；默认 LRU，也提供 LFU、SLRU、priority、TLRU 等场景策略 | 策略可用性、配置与默认值按版本核对；策略保护不等于永久 pin |
| [Session-aware Radix Cache 文档](https://docs.sglang.io/docs/advanced_features/session_radix_cache.md) | A：项目官方滚动文档 | 当前统一 RadixCache 可登记 session references；未引用 KV 优先淘汰；引用是软保护，仍可能在内存压力下淘汰；调用方仍需完整传入每轮 prompt | 功能仅适用于文档列出的 UnifiedRadixCache；当前接口和 lifecycle 参数按部署版本验证 |
| [vLLM Automatic Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | A：项目官方滚动文档 | APC 缓存已有请求的 KV；复用 prompt 开头最长的完整 block 序列；后续 block hash 包含此前 token 前缀 | 页面包含 hybrid model 特例；比较时不把当前标准 attention 口径推广到全部 KV cache 架构 |

## 章节修订约束

- 用固定业务规则和不同用户请求的客服场景解释共享前缀，先讲何时省掉重复 prefill，再讲树结构名词。
- 把 Radix tree 的图作为解释模型；标明真实缓存以 page size 和后端能力为边界。
- 不把普通 cache、vLLM APC 写成只能按完整 prompt 做查找；对照双方的数据结构、匹配单位和运维选择，不下绝对胜负结论。
- 将 longest prefix 限定为“当前 cache namespace 与支持粒度内可复用的最长前缀”。相同 token 仍需处于相容模型/缓存命名空间；多模态 cache 还需处理媒体身份。
- 将引用保护、活动请求锁和 session-aware soft protection 分开；将 LRU 作为常见默认，而不是唯一可用淘汰策略。
- 收益表述聚焦重复 prefill 和 TTFT 的可能改善；TPOT/总吞吐须按工作负载测量。命中率单项不足以证明端到端收益。
