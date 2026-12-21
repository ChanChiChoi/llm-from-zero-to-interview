# 第二十四册第五十章：Prefix cache 与 prompt cache 证据记录

检索日期：2026-12-09

## 研究问题与范围

本次正文研究围绕初学者要实现和调试的教学版 prefix cache：KV block 身份如何形成，新请求怎样找最长连续前缀，cache 命中后如何初始化请求、只计算 suffix，以及共享 block 的引用、淘汰、隔离和性能评估。另核对全 prompt hit 时首个生成 token 所需 logits 的处理。

范围限定为文本 token、paged KV、完整 block 的 exact-prefix lookup。文中比较 prompt/result/semantic cache 只用于划清概念职责，不提供产品 API、费用或部署参数指南。

## 主要发现与采用边界

1. **复用对象是 KV，不是答案。** vLLM 的 Automatic Prefix Caching 文档将其定义为复用相同 prompt prefix 的 KV cache，使新请求跳过共享部分的重复计算；OpenAI 当前 prompt caching 文档也说明它保存可复用前缀的 KV tensors。前者是推理引擎设计，后者是特定产品的公开行为，两个名称的产品边界不能互换。
2. **查询只沿 prompt 开头的连续匹配前缀进行。** vLLM 当前 feature 文档描述复用最长的完整 block 前缀；第一个不同 token 影响其后依赖上下文的 block。设计文档将 block key 与此前缀、当前 token IDs 及额外身份信息关联。结论限定于文档描述的普通 KV block 路径；混合状态、滑窗和 hybrid cache 需要按目标 release 核实。
3. **引用计数与 cache residency 是两件事。** vLLM stable design 说明 block pool、cache hash 映射、request block 列表、引用计数和 free queue 的关系；cache hit 增加引用，分配时可能移除将被覆盖块的 cache 映射。本章为便于初学者实现，采用显式 cache 引用的教学模型，同时说明 vLLM v1 版本可把未活动但仍缓存的 blocks 留在 free queue，不能按字段名推断所有实现相同。
4. **缓存注册要等 KV 真正完成写入。** vLLM 工程团队的 Anatomy 文章展示按当前 block tokens、父 hash 与额外元数据建立 key，随后查找并关联实际 KV block；本章据此将“完整 block 已写入 KV”列为教学实现的发布前置。具体同步点仍属于 engine 实现约定。
5. **全 prompt hit 仍可能需要重算末尾输入。** vLLM v0.34.0 KV cache manager 源码 API 注释明确说明：全 token 命中时要重算最后 token 以取得 logits；由于分配要求 block 对齐，可能重算整个 block。本章将其作为该版本的核对实例，并为只缓存完整 blocks 的教学实现选择保守路径：不复用覆盖最后 prompt token 的 block。其他目标版本应重新读取对应代码。
6. **多模态和多租户需要额外 cache identity。** vLLM stable design 对图片占位符与前端图像 hash 的关系作了说明；其公开文档也描述 cache salt。Salt 可限制跨请求的前缀共享范围，不等于完整认证、授权或租户隔离。
7. **收益有条件。** 重复长前缀可能减少 prefill 工作量，进而影响 TTFT；decode 过程仍需继续，cache 占用的 GPU KV 也没有消失。hit request 比例不足以表明省了多少 token 或端到端延迟是否改善，故正文要求同时看 hit tokens、suffix prefill、TTFT、队列等待、吞吐与 KV 占用，不给通用加速数字。
8. **Result 与 semantic cache 的命中动作不同。** Redis 官方 semantic cache 文档描述基于 embedding 相似度查找已存响应，命中后直接返回响应；这种近似匹配将“相似”作为返回旧答案的条件，需独立验证误命中代价。它不是 prefix KV reuse。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) | vLLM stable feature 文档；2026-12-09 | prefix KV reuse、最长完整 block 前缀、重复长文档查询的适用场景 | 所有模型/状态类型均采用同一匹配粒度，或固定 TTFT/吞吐收益 |
| [Prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/) | vLLM stable 设计文档；2026-12-09 | v1 block pool、hash、额外身份字段、request refs、free queue、分配和 eviction、多模态图片 hash | 每个 vLLM release 或其他框架都使用同样字段、队列和 ref-count 语义 |
| [KV cache manager API](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/core/kv_cache_manager/) | vLLM v0.34.0 API 源码文档；2026-12-09 | full-hit 时为 logits 保留末 token；block alignment 可能导致整个 block 重算；prompt-logprobs/pooling 路径跳过 lookup 的注释 | 其他版本和所有模型路径完全一致 |
| [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html) | vLLM 工程团队博客，2025-09-05；2026-12-09 阅读 | 用同一 long prefix 对照请求解释 hash、cache lookup、block 关联、ref 与淘汰生命周期 | 所有框架的实现字段，或文章示例之外的生产收益 |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) | Zheng 等，2023 论文；2026-12-09 阅读 | 论文版本的 RadixAttention、radix-tree 前缀搜索、KV reuse 与 eviction 概念 | 当前 SGLang 的全部实现细节和当前线上性能 |
| [Memory management: PagedAttention, prefix caching, RadixAttention](https://mseyfi.github.io/llm-vlm/inference/memory-management-pagedattention-prefix-caching-radixattention.html) | 公开课程式 notes；2026-12-09 阅读 | 以共享法律文档开头解释相同 KV、hash chain、block lookup、LRU 与小例子，供构思讲解路径 | notes 中所有默认值、性能数字和跨版本结论 |
| [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) | OpenAI 当前 API 产品文档；2026-12-09 | 产品 prompt caching 的 KV 状态、breakpoint、provider-specific input 组织与产品规则 | 本地 engine 的缓存粒度、费用、阈值和生存期 |
| [Redis semantic cache](https://redis.io/docs/latest/develop/use-cases/semantic-cache/) | Redis 当前产品文档；2026-12-09 | embedding 相似度查询与缓存响应直返的 semantic-cache 用法 | 任一领域内可安全复用近似答案，或所有 semantic cache 均采用相同实现 |

## 检索与未验证事项

检索词覆盖 vLLM prefix caching design / hash parent / extra metadata / ref count / free queue / eviction / full prompt last-token logits；OpenAI prompt cache KV prefix；SGLang RadixAttention prefix reuse；Redis semantic response cache；以及 beginner notes、engineering walkthrough。

本次查阅了上表指定官方文档、工程博客、论文和 notes。没有 checkout vLLM/SGLang 源码，没有运行引擎或压测，没有验证本地显卡上 hit rate 与 TTFT 的变化，也没有复现哈希碰撞或多租户侧信道。以上均不作为本章实测结果。目标部署的模型支持、hash 配置、cache block size、指标名称与产品提示缓存规则都应按目标版本复查。

