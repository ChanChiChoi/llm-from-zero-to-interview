# 第 50 章：实现 prefix cache 和 prompt cache

## 50.0 本讲范围与资料

上一章已经把 KV cache 放进了 block pool：请求不再要求一整段连续显存，而是通过 block table 找到自己使用的 KV blocks。本章接着解决一个常见浪费：多条请求的开头完全相同，为什么每次都要把这段前缀重新跑一遍模型？

我们会在教学版 paged KV cache 上加入一层前缀索引。它只做一件事：找到新请求开头已经算过的完整 token blocks，让请求直接引用这些 KV，再计算还没有命中的部分。讲解从一份固定的产品手册和不同用户问题开始，沿同一组 token 追踪查找、引用、prefill 和释放。

本章的固定实现范围是单模型、文本 token、单个 block pool、按完整 block 做精确前缀匹配。生产引擎会有不同的缓存粒度、哈希算法、淘汰规则和多模态路径。正文提到 vLLM 或 SGLang 时会说明具体来源和版本边界。前缀缓存的 block 身份、引用与淘汰，参考 [vLLM prefix caching 设计文档](https://docs.vllm.ai/en/stable/design/prefix_caching/)；缓存如何减少重复前缀 prefill，参考 [vLLM Automatic Prefix Caching 使用文档](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) 和 [vLLM 工程团队的系统讲解](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html)。

## 50.1 本章目标

读完本章，你应该能做到这些事：

- 说明运行时 prefix cache 保存的是什么，以及它和产品文档里常说的 prompt cache、result cache、semantic cache 有什么区别。
- 说清楚为什么 paged KV cache 的 block table 适合共享前缀。
- 给一个完整 KV block 建立稳定身份，解释父前缀、模型配置、LoRA、租户和多模态数据为什么可能影响身份。
- 沿一条请求走完最长前缀查找、block 引用、suffix prefill、生成、释放和淘汰。
- 区分“少做了多少 prefill 计算”和“为缓存占用了多少 KV 显存”，并用合适的指标判断缓存是否值得保留。
- 解释全 prompt 命中时为什么仍要留意最后位置的 logits，并说明具体处理方式可能随引擎和版本变化。

## 50.2 先划清边界：prompt cache vs prefix cache

先看一个真实任务：一个问答服务每次都附带同一份产品手册，用户问题各不相同。模型此前已经读过手册的 token，但新请求仍要把整份手册重新 prefill。若引擎能复用这段手册对应的 KV，新请求只需处理新的问题部分。

这里的 prefix cache 指推理引擎内部的 KV 前缀复用。它不保存最终答案，也不判断两句话的含义是否相近。prompt cache 这个词在不同产品里含义不完全统一，有些 API 产品把精确前缀 KV 复用也称作 prompt caching；所以看到名称时要看它实际保存什么、按什么条件命中、命中后还会不会调用模型。

| 机制 | 保存什么 | 如何命中 | 命中后做什么 | 主要风险 |
| --- | --- | --- | --- | --- |
| 运行时 prefix cache | 已计算的 KV blocks | token 前缀完全匹配，且模型与缓存命名空间兼容 | 复用前缀 KV，只计算未命中部分，再生成新答案 | 身份键错误、显存占用、跨租户可观察性 |
| 产品或 API prompt cache | 依产品而定；一些服务缓存可复用前缀的 KV 状态 | 由该产品的 token 阈值、断点、保留期和请求设置决定 | 通常仍处理新输入并生成新答案 | 把某产品的阈值、价格或缓存规则当成通用规则 |
| result cache | 已完成请求对应的响应 | 请求键完全匹配 | 直接返回旧响应，可能完全不调用模型 | 请求上下文变化后返回过时答案；键不全导致串用户 |
| semantic cache | 查询向量、响应及过滤元数据 | 新查询与旧查询的相似度超过配置阈值 | 直接返回相似查询的旧响应 | 相似不等于等价，可能把不同条件的问题误判成同一个问题 |

例如 OpenAI 当前 API 文档把 prompt caching 描述为保存可复用前缀的 KV tensors；这属于具体产品的公开行为，阈值、断点、费用与保留策略仍应按所用模型和 API 版本查询，不能直接照搬到本地引擎。[OpenAI Prompt Caching 文档](https://developers.openai.com/api/docs/guides/prompt-caching)

本章实现的是第一行。它命中后，模型仍会处理新问题并生成新答案。即使用户文本的意思相近，只要 token 前缀不完全相同，就不能把它当作 prefix cache 命中。语义缓存是另一种应用层策略，准确性需要单独验证；Redis 的 [semantic cache 文档](https://redis.io/docs/latest/develop/use-cases/semantic-cache/) 展示了相似度查询后直接返回旧响应的做法。

## 50.3 为什么必须建立在 paged KV cache 上

Paged KV cache 已经把每个请求使用的缓存拆成固定大小的物理 blocks，并用 block table 描述逻辑顺序。这个结构正好能表达“两个请求共用开头的几个 blocks，后面各用自己的 blocks”。

假设物理 block 8 保存手册开头，block 3 保存手册后半段。请求 A 和请求 B 的 block table 可以分别是：

| 请求 | block table |
| --- | --- |
| 请求 A：手册 + 问题 A | 8 → 3 → 5 |
| 请求 B：手册 + 问题 B | 8 → 3 → 11 |

两条请求共同引用物理 blocks 8 和 3；问题 A 与问题 B 的 KV 则分别放在 5 和 11。这里没有把手册的 KV 再复制一份。cache 索引负责告诉新请求“对应的物理 block 在哪里”，block table 负责让 attention 执行时按正确顺序读到这些数据。

如果每个请求只有一块私有、连续、不可共享的 KV 区域，复用就得额外实现子区间引用、复制和并发写保护。教学版先利用 paged cache 已有的 block table 和 block pool，把工作集中在“怎样判定 block 相同、怎样安全共享和回收”上。

## 50.4 第一版范围

为了先把主要机制讲明白，第一版做以下约束：

- 一个固定模型与一组固定权重；请求先按文本 token IDs 处理。
- 使用第 49 章的 paged KV block pool 和 request block table。
- 缓存只按完整 block 建索引；命中必须是 prompt 开头连续的一串 blocks。
- block key 由当前 block、此前缀和必要的命名空间信息共同决定。
- 命中后增加引用；未命中部分走原有 prefill。
- 缓存没有语义相似匹配，也不返回旧答案。
- 暂不实现跨进程共享、远端 KV、分层缓存、复杂 cache-aware scheduler 或专用多模态数据管线。

这是教学实现的边界，不是所有生产系统必须采用的唯一方案。当前 vLLM 文档描述了按 block 匹配的实现，同时也记录了不同 cache group、混合状态模型和匹配粒度方面的额外约束；SGLang 的 RadixAttention 则使用 radix tree 来组织共享前缀。两者可以帮助我们认识真实系统的选择，但不应把某个 release 的类名或默认参数当作永久架构。[vLLM 设计文档](https://docs.vllm.ai/en/stable/design/prefix_caching)；[SGLang 论文](https://arxiv.org/abs/2312.07104)

## 50.5 最小数据结构

实现前先把“数据放在哪里、谁在引用、怎样找到”分清楚。

| 结构 | 保存什么 | 解决的问题 |
| --- | --- | --- |
| Block pool | 固定数量的物理 KV blocks | 哪些显存槽可以分配给请求 |
| Cache index | block key → 物理 block ID | 新请求怎样查到匹配 KV |
| Request block table | request ID → 按 token 顺序排列的物理 block IDs | attention 怎样读取一个请求的 KV |
| 引用信息 | 每个 block 的活动请求引用数，以及 cache 是否仍持有它 | 请求结束或淘汰时，block 能否安全回收 |
| Eviction queue | 可淘汰缓存项的访问顺序 | 显存紧张时先清除哪些缓存项 |
| Request progress | prompt token IDs、已计算 token 数、输出 token IDs | suffix 从哪里开始处理、之后怎样恢复生成 |

Cache index 中存的是 block ID，不是 KV 的副本。查找成功后，新请求将命中的 ID 写进自己的 block table，后续 attention 就能访问这批物理 KV。

Cache index 和 request block table 的职责不能混为一谈：前者是“用内容身份找候选物理块”，后者是“这个请求按什么顺序读块”。若缓存命中后只改了一个表，另一个状态没有同步，BatchBuilder 就可能给 attention 传错块。

## 50.6 ref count 的含义

加入 prefix cache 后，block 可能同时被活动请求使用，并被 cache 留作以后复用。教学版把这两种占用都算作 block 的引用：

- 每个活动 request block table 对 block 持有一个引用。
- 仍在 cache index 中、可供以后查找的 block 持有一个 cache 引用。
- 引用数归零后，物理 block 才能回到可分配池。

拿上面的共享 block 8 举例：它被请求 A、请求 B 引用，同时 cache 也保留了它；总引用数是 3。请求 A 结束后减为 2；请求 B 结束后减为 1；cache 淘汰它、删除索引并释放 cache 引用后，才减为 0。

这里的引用数用于防止“一个请求还在读，另一个动作却把 block 分给新请求”。它不是 cache 命中次数，也不等于请求数。一次请求完成释放时，要按它自己的 block table 逐块释放活动引用，不能把 cache 的引用一起清掉。

真实引擎的计数约定可能不同。比如 vLLM v1 的设计将活动引用计数与 free queue 中仍可命中的缓存项分开管理：没有活动请求使用的缓存块可以留在 free queue 中，直到即将重新分配时再清除缓存映射。本章用显式 cache 引用来讲生命周期；读具体代码时，要先确认目标版本里 ref count、free queue 与 cache residency 各自表示什么。[vLLM block pool 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)

## 50.7 block hash 包含什么

不能只用“当前这一块里有哪些 token”作为 key。Transformer 中某个 token 的 KV 还受它之前上下文的影响。同样的 token block 放在不同前缀后面，计算出的 KV 可能不同。

最直观的做法是把 key 串成一条链：

- 第 0 个 block 的 key 由缓存命名空间和第 0 块 token IDs 生成。
- 第 1 个 block 的 key 由第 0 块的 key 和第 1 块 token IDs 生成。
- 后面的每块都把上一块 key 带进来，再加入本块内容。

例如 block size 为 4：

| 块 | token IDs | key 的组成 |
| --- | --- | --- |
| 第 0 块 | 21、22、23、24 | 命名空间 + 21、22、23、24 |
| 第 1 块 | 31、32、33、34 | 第 0 块 key + 31、32、33、34 |
| 第 2 块 | 41、42、43、44 | 第 1 块 key + 41、42、43、44 |

如果新 prompt 在第 0 块就不同，后续块即使恰好含有相同 token，也不能沿用旧 key。因为它们所在的完整前缀不同，KV 的因果上下文也不同。

除 token IDs 和父前缀外，key 还需要区分会让 KV 变得不同的运行条件，例如模型权重版本、LoRA adapter、位置编码/attention 配置，以及多模态输入的身份。多租户部署可以把租户级 cache salt 加入命名空间。tokenizer 和输入处理器版本通常属于生成 token IDs 的上游边界；即使同一段文本被切成了不同 token，token-ID key 也不会误认为相同，但把处理版本纳入命名空间有助于避免配置切换时复用旧条目。

哈希函数用于快速索引，不代表“相同语义”或“相同响应”。教学实现至少应选碰撞风险可接受的哈希，并在安全边界要求高时考虑额外身份校验。vLLM 文档也明确提示，非密码学哈希在共享环境中存在理论碰撞和信息泄漏风险；具体选项和默认值会随版本变化。[vLLM 哈希与多模态缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)

## 50.8 只缓存 full blocks

第一版只让已经填满的 block 进入 cache。假设 block size 是 4，当前前缀有 6 个 token：

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 所属 block | block 0 | block 0 | block 0 | block 0 | block 1 | block 1 |

block 0 已经完整，可以被登记。block 1 只有两个 token，后续生成还会继续向它写 KV；此时若另一个请求也引用这个半满 block，两个请求后续写入就可能互相影响。为了避免 copy-on-write 等额外机制，教学版不共享半满块，也不在它填满前公布 key。

这会带来一个很直接的结果：共享前缀长度不是 block size 的整数倍时，尾部不足一个完整 block 的 token 仍要重新计算。更大的 block 可以减少索引数量，但也可能把更多共享 token 留在未命中的尾部；更小的 block 能更细地复用，但管理与元数据开销可能增加。目标 runtime 也可能使用更细匹配单位或特定模型的对齐要求，不能把本章的整块规则推广到所有系统。

## 50.9 把 prompt 切成 full blocks

查找前，先把已经完成 tokenization 的 prompt token IDs 按 block size 切分。不要拿原始字符串切词，也不要拿字符长度估算 KV blocks。

假设 block size 是 4，prompt 有 11 个 token IDs：

| 部分 | token IDs | 是否能查 cache |
| --- | --- | --- |
| 完整块 0 | 0–3 | 可以 |
| 完整块 1 | 4–7 | 可以 |
| 尾部片段 | 8–10 | 第一版不查、不共享 |

把文本 tokenization 放在缓存前面有两个好处：缓存匹配使用模型真正看到的输入序列；tokenizer 的空格、特殊 token 等差异不会被文本外观掩盖。多模态请求需要把输入处理器产出的媒体身份也纳入 key，后文会说明。

## 50.10 查找最长命中 prefix

新请求到达后，从 prompt 的第一个完整 block 开始，按顺序生成 key 并查询 cache index：

1. 计算第 0 块 key。命中后，将对应 block 记入请求的临时命中列表。
2. 用刚命中的 key 作为父前缀，计算第 1 块 key。继续查找。
3. 一旦遇到第一个 miss，就停止查找。
4. 已连续命中的 blocks 构成可复用的最长前缀，后面的 token 交给 suffix prefill。

为什么在第一个 miss 就停止？因为自回归模型后面的 KV 依赖此前所有 token。前面某个 token 不同，即使后面一段文字恰好一样，后续 KV 仍不相同。对比时不能跳过 miss 再去查更后面的块。

再看同一份手册的请求：block size 是 4，手册 token IDs 为 0–11。问题 A 和问题 B 分别接在第 12 个位置后面。如果手册三个完整 blocks 已经缓存，请求 B 从第一个块开始会连续命中三次；如果问题中的一个 token 在手册内部发生变化，查找到变化所在 block 时停止，后面的旧块都不再复用。

## 50.11 cache hit 后如何初始化 request

继续使用“12-token 手册 + 一个问题 token”的例子。三个手册 blocks 已经缓存，请求 B 的问题是新内容：

| 字段 | 初始化结果 |
| --- | --- |
| prompt token IDs | 手册 12 个 token + 新问题 token |
| request block table | 先接上手册对应的 3 个缓存 block |
| 命中 token 数 | 12 |
| 已计算 token 数 | 12 |
| 下一段 prefill 的起点 | prompt position 12 |
| 输出 token 数 | 0 |

“已计算 12 个 token”表示这些位置的 KV 已存在，不表示新请求重算过它们。请求仍需为新问题分配 block，并执行 suffix prefill。引擎要把命中 block 的活动引用加上，避免查找结束到请求真正释放之间发生淘汰或重分配。

cache lookup、引用增加和 request block table 初始化要作为一个一致的状态变更处理。若先返回物理 block ID，之后才增加引用，恰好遇上并发淘汰时，ID 可能已指向另一份 KV。

## 50.12 只 prefill suffix

Cache hit 省掉的是已命中前缀的重复前向计算，不是让后缀脱离前缀独立运行。

新问题 token 的 attention 仍需要读取手册对应的 KV。BatchBuilder 因而要把三部分关系传给模型执行：

- 命中前缀在 request block table 中对应的 blocks。
- 从已计算 token 数开始的 suffix token IDs。
- suffix 在完整 prompt 中的原始位置，而不是从位置 0 重新编号。

比如命中前 12 个 token、问题有 5 个 token，prefill 只提交这 5 个新 token；它们的位置仍是 12 到 16。若位置编号错误，模型就会把问题当成一条全新序列，结果与完整 prompt prefill 不一致。

长 suffix 可以继续分成多个 chunk。每一段只提交当前尚未计算的 token，但保留同一个 request block table 和递增的位置。每个 chunk 完成后更新已计算 token 数，直到整段 prompt 处理完毕。

## 50.13 prefill suffix 前还要分配 blocks

命中 12 个 token，并不表示剩余 5 个 token 不需要 KV 空间。继续执行前仍要为 suffix 和后续生成准备 block capacity。

第一版按完整 block 对齐分配：已命中的完整 blocks 加进 request block table；未命中的 token 从下一逻辑位置开始放入新分配的 blocks。若 suffix 超过一个 block，就按需再申请 blocks。已缓存前缀的物理空间仍然被占用，只是它不需要重复计算。

这两个成本要分开看：

- **计算成本**：前缀命中后，少做相应的 prefill。
- **显存成本**：前缀的 KV 仍在 GPU 上，缓存保留越多，可分给新请求的空间可能越少。

如果本次调度无法取得 suffix 所需 blocks，scheduler 应按已定义的 admission、等待或回收策略处理，不能把请求标成“已命中”后无限期卡住。下一章会继续讲 block 压力下的 preemption、recompute 和 swap。

## 50.14 什么时候把 block 加入 cache

不能在“已经知道这块将来可能被复用”时提前登记。Cache entry 必须指向完整、已计算、可被后续请求安全读取的 KV block。

对 prompt prefill 来说，某一整块的 forward 已完成、KV 已写入 pool 后，才可以计算 key 并登记。对于生成过程，新 token 先由前一位置的 logits 采样出来；这个新 token 对应的 KV 通常要等它实际进入下一次模型 forward 后才写入。只有其 KV 已真实存在，并且该 block 完整时，才可缓存。

另一条边界是数据完整性：正在写入的 block、部分 prefill block、已被释放或即将复用的物理地址，都不能提前挂在可查找索引上。必要时在模型执行完成的调度边界集中发布 cache entry，并确保 lookup 也遵守相同的同步规则。

## 50.15 register_cached_block

把登记过程理解成给一块已经算完的 KV 建立可查找的名字：

| 检查或操作 | 为什么要做 |
| --- | --- |
| 确认该 block 已填满，且 KV forward 已完成 | 避免把不完整或仍在写入的数据交给其他请求 |
| 使用前缀链、token IDs 和兼容的命名空间生成 key | 同一块 token 放在不同模型、adapter 或父前缀后不能误命中 |
| 查询 key 是否已存在 | 同一批并发请求可能刚刚计算出相同前缀 |
| 处理重复 key | 可安全合并时复用既有块；不能安全合并时保留独立块，但不得覆盖仍被引用的旧块 |
| 将 key 映射到物理 block，并建立 cache 引用 | 让未来请求能找到它，也让它在引用期间不被重分配 |
| 更新可淘汰顺序与统计 | 后续压力下可以按策略回收，并能看出注册和命中情况 |

实际实现可以把这些动作放在 BlockManager 或 KV cache manager 中，名字和边界由具体项目决定。重点是 cache entry 的创建、block 的引用保护和设备 KV 写入完成要有明确顺序。不能让调度器查到一个 key，却读到尚未写完或已经重新分配的 block。

## 50.16 request 结束时如何释放

请求正常结束、用户取消、超时或执行异常时，都要释放它在 request block table 上的活动引用。

沿用刚才的 block 8：假如 block 8 由请求 A、请求 B 和 cache 同时引用。请求 A 结束后只减掉 A 的一份引用；请求 B 仍能继续读取。请求 B 也结束后，cache 仍能查到它。只有 eviction 删除 cache key 并释放 cache 引用后，block 才能回到可分配池。

释放逻辑应具备以下性质：

- 每份活动引用最多释放一次；取消和异常清理不能重复扣减。
- 共享 block 的一个请求结束，不影响其他请求的 block table。
- 删除 cache key 只移除以后查找的能力，不得破坏仍在运行请求的物理 KV。
- 物理 block 回收前，先确认引用为零；重新分配时清除旧 block key，防止旧映射指向新内容。

实际实现可能把 cache-only block 放入 free queue，令其 ref count 为零但暂时保留 key；也可能像本章的教学版那样让 cache 自己持有一份引用。无论采用哪种约定，都要保证只有同一个时刻的状态转换能决定谁拥有 block，不能同时出现“可写入”和“可被其他请求读取”。

## 50.17 cache eviction 第一版怎么做

Cache 保留越多，未来命中的机会可能越高，但可用 block 也越少。第一版可以在空闲 blocks 低于水位时，从“只有 cache 引用、没有活动请求引用”的条目中按 LRU 淘汰：

1. 找到最久没有被命中的可淘汰 cache entry。
2. 从 cache index 和 LRU 队列中移除它。
3. 释放 cache 对应的引用。
4. 如果 block 引用数归零，就把物理 block 交回 pool。
5. 直到满足本次分配目标，或已经没有可淘汰的缓存块。

如果一个缓存 block 仍被活动请求引用，就不能回收其 KV。实现可以先去掉它的 cache key、释放 cache 引用；待活动请求结束后，再按实际引用数回收。不要因为缓存空间不足就直接覆盖活动请求正在读取的 block。

不同系统会把未活动缓存块保留在 free queue 中，并在下一次分配它们时才清除旧映射；也有系统把 cache hold 与 free pool 分得更清楚。vLLM 的公开设计描述了 cache hit 增加引用、必要时把 block 从 free queue 移走、分配时可能清除被复用 block 的 cache mapping。淘汰顺序、队列语义和引用计数都应按目标版本阅读源码或文档确认。[vLLM v1 操作流程](https://docs.vllm.ai/en/stable/design/prefix_caching/)

第一版可以用 LRU 作为教学策略，但不应说它总是最优。热点前缀、租户公平、缓存成本、生成长度和预期未来请求都会影响策略。先保证可以安全回收，再用实际 workload 比较 LRU、LFU、TTL 或更复杂策略。

## 50.18 prefix cache 对 scheduler 的影响

Scheduler 要区分“这条请求有多长”和“这一步需要新计算多少 token”。

对于 prefill token budget，已命中的前缀不应再次计入新 prefill 工作量；否则 scheduler 会低估缓存价值，把已经就绪的 KV 也当成需要重新跑模型的 token。与此同时，内存 admission 仍要按完整请求需要的 KV blocks 考虑：命中前缀减少计算，却不自动释放这些物理 blocks。

命中也不等于必须优先调度。若 scheduler 总让大命中请求先跑，可能让低命中、短请求排队更久。是否按命中长度调整优先级，是吞吐、TTFT、公平性和队列等待时间之间的策略选择。应先正确报告当前请求的 cache hit tokens 和 suffix prefill tokens，再用压测决定调度策略。

## 50.19 cache hit 后的状态机

Cache hit 不会创建一条绕过正常生成流程的“捷径请求”。它只改变新请求从哪个 token position 开始 prefill，以及 request block table 的初始内容。

请求可以沿下面的状态走：

接收 prompt → tokenize 与建立 cache key → 查最长连续前缀 → 引用缓存 blocks → 分配 suffix blocks → prefill 未命中 token → prompt ready → decode → 正常结束或取消 → 释放活动引用

状态更新要和执行进度一致。比如 hit 后将已计算 token 数设为 12，BatchBuilder 就应从 position 12 开始拿输入；如果 block table 只附上了两个命中块，却把已计算 token 数记成 12，模型就会跳过没有对应 KV 的内容。

## 50.20 BatchBuilder 需要注意什么

BatchBuilder 收到一个有 cache hit 的请求时，要同时处理“哪些 KV 已存在”和“哪些 token 本轮需要计算”。

它需要核对：

- request block table 的顺序是完整 prompt 的逻辑顺序，包含共享的旧 block 与新分配的 block。
- 本轮输入从已计算 token 数开始，不重复提交命中前缀。
- token position 使用完整序列的位置；命中长度只是计算跳过量，不会把位置重置为零。
- attention metadata 能把共享的物理 blocks 交给 kernel，并保留必要的序列长度和 block-table 信息。
- 共享块只能读，不能让两个请求同时写同一个可变 block；第一版只共享 full blocks 正是为了避免这种写冲突。

如果请求进入 chunked prefill，后续 chunk 要从上一个 chunk 结束处继续。每次调度后按真实完成量更新 request 的已计算 token 数，不能只按计划提交的 token 数前进。

## 50.21 OutputProcessor 需要注意什么

Prefix cache 命中后，不会直接产生回答文本。命中项只有输入前缀对应的 KV，不包含某个请求的新问题答案，也不包含新请求应返回给客户端的 stream 事件。

当 suffix prefill 完成后，engine 必须拿到最后一个 prompt token 位置的 logits，再按该请求的采样参数选择第一个输出 token。后续 decode、停止条件、streaming、客户端断连和 finish reason 仍按普通请求流程处理。

如果请求已取消或 suffix 执行失败，OutputProcessor 不能把一个 cache hit 误报成成功响应；它要将终止结果送到统一清理路径，释放该请求的活动 block 引用。

## 50.22 全 prompt 命中怎么办

如果 prompt 的所有 token 都能在 cache 中找到，容易产生一个问题：KV blocks 已有，为什么还要运行模型？

本章保存的是 K/V 张量。要采样 prompt 后面的第一个生成 token，引擎还需要最后一个 prompt token 位置经过模型计算得到的 logits。K/V 本身不能还原这组 logits。因此，“全 prompt KV 命中”不等于“下一 token 已经可采样”。

教学版采取保守处理：只复用结束位置严格早于最后一个 prompt token 的完整 blocks，把覆盖最后 token 的 block 留给 prefill。这样 suffix 一定会走模型并产生首个输出需要的 logits。比如 block size 为 4、prompt 长度为 8，最多复用前 4 个 token 对应的 block，第二块仍要重算；如果 prompt 长度为 9，则可以复用前 8 个 token，最后一个 token 单独进入 suffix prefill。

这是本章固定粒度下的简单政策，不等于所有引擎都必须重算同样多的 token。vLLM v0.34.0 的 KV cache manager 明确设置最大命中长度为 prompt length 减一，以取得最后位置 logits；由于 slots 分配要求对齐，文档注释说明这可能导致重算整个 block，而不只是最后一个 token。[vLLM v0.34.0 KV cache manager](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/core/kv_cache_manager/)

若请求还要求返回每个 prompt token 的 logprobs，或走不以生成 logits 为目标的 pooling 路径，普通 prefix lookup 可能不足以满足输出契约。vLLM 所查版本的实现对此类请求会关闭相应 cache lookup。教学实现可以先拒绝这类组合，或让请求走完整 prefill；不能默默返回不完整结果。

## 50.23 和 result cache 不一样

两个系统的缓存命中，看起来都是“快了”，但命中后做的事情不同。

| 检查项 | Prefix cache | Result cache |
| --- | --- | --- |
| 缓存对象 | 输入前缀的 KV blocks | 已生成的最终响应 |
| 命中后是否跑模型 | 跳过命中前缀的 prefill，继续处理 suffix 并生成 | 通常直接返回旧响应 |
| 对采样变化的反应 | 新请求仍按自己的 temperature、top-p、seed 等配置生成 | 若直接复用响应，采样配置必须参与 key 或明确忽略 |
| 需要区分的状态 | 模型、token 前缀、adapter、cache namespace 等 | 用户权限、完整输入、模型/工具版本、检索上下文、采样与策略等 |
| 常见失败 | KV 身份错配或资源管理错误 | 返回过期、错用户或不符合当前采样要求的答案 |

Prefix cache 不应让用户觉得系统把相似请求当成同一答案。语义缓存会故意牺牲精确请求匹配，按相似度复用旧结果；例如“商品能退吗”和“超过 30 天还能退吗”可能语义相近，却需要不同答案。是否允许这种近似命中，要由应用针对领域、阈值、metadata 过滤和错误后果独立评估。

## 50.24 cache salt 和租户隔离

共享 cache 可以让多个租户共用相同的公开 system prompt，但也会让缓存命中/未命中的执行时间有所差别。在允许用户构造探测请求并观察延迟的服务中，这种差异可能泄漏某条前缀是否刚被其他租户使用。

Tenant salt 的作用是把不同租户的缓存 key 分开：即使 token 前缀相同，租户 A 的 key 与租户 B 的 key 也不同。这样会减少跨租户复用，但能缩小通过命中行为观察其他租户缓存的机会。vLLM 官方文档把 cache salt 描述为限制前缀共享范围的手段，也提示它不是完整租户隔离、安全授权或信息治理方案。

隔离还应由服务认证授权、数据分区、请求路由、日志控制和安全审查共同保证。不要把 salt 当作访问控制，也不要把 salt 值记录进普通请求日志。若缓存仅按租户隔离且公开前缀占用很大，可以测量单独 namespace 与全局共享之间的命中和资源取舍。[vLLM cache salt 设计说明](https://docs.vllm.ai/en/stable/design/prefix_caching/)

## 50.25 LoRA 和模型版本

KV 是模型对具体上下文计算出的状态。相同 token IDs 换了权重或 LoRA adapter，得到的 KV 可能不同。因此，模型 revision 和 adapter identity 必须属于 cache namespace；模型热更新或 LoRA 版本切换时，应使用新命名空间或明确清理不兼容条目。

还要考虑会改变计算结果或 KV 布局的配置，例如位置编码设置、attention 变体、缓存格式或 KV dtype。实际需要哪些字段，要结合目标模型与 runtime 的兼容约定确认。tokenizer 的职责是把用户输入变成 token IDs；对 KV 精确匹配而言，token IDs 本身是 key 的输入，而 tokenizer/模板版本可以作为防止输入处理切换误复用的 namespace 字段。

采样参数通常不改变已经给定 token 序列对应的 prompt KV，所以不必仅因 temperature 变化就让 prefix cache 失效。但 result cache 返回的是答案，必须重新判断采样参数是否应进入结果 key。这也是两类缓存不可混成一个字典的原因。

## 50.26 多模态输入

多模态模型的文本中可能只有一个图片占位符，但真正进入模型的是图片处理后的一组视觉表示。两张不同图片可以对应同样的占位 token；如果 key 只包含文本 token IDs，就可能把图片 A 的 KV 错配给图片 B。

因此，多模态 prefix cache 还要把实际媒体身份或处理后内容指纹纳入 cache identity，并保证顺序、分辨率、裁剪、时间戳等会影响模型输入的处理条件也一致。音频和视频同理：不能只看占位符文本，还要核对音频片段、视频帧以及对齐信息。

Cache key 不一定要保存原始媒体字节；可以用受控的内容 hash 或处理结果身份。但其范围和生命周期要符合隐私、安全与数据保留要求。vLLM 的设计文档专门说明了图片占位符需要和前端图像处理器生成的 image hash 一起进入对应 block hash；这属于具体实现说明，其他 runtime 的多模态编码方式可能不同。[vLLM 多模态 block hash 说明](https://docs.vllm.ai/en/stable/design/prefix_caching/)

## 50.27 日志设计

日志是用来回答“请求到底命中了多少、从哪里开始重算、为什么没有命中”，不是为了打印整个用户 prompt。可以记录：

- request ID、模型与 adapter 的版本标识、缓存开关和请求类型。
- prompt token 数、命中 token 数、suffix prefill token 数、cache hit/miss。
- 首个 miss 所在 block 的位置或归类后的原因，例如前缀变化、namespace 不同、尾部不完整、条目已淘汰。
- cache lookup 耗时、suffix prefill 耗时、TTFT，以及请求结束状态。
- 为排查生命周期问题使用的 block ID、引用增减事件和 eviction 原因，但应按权限控制并避免无限期保存。

不记录原始 prompt、用户媒体、令牌、tenant salt 或可反推出内容的 cache key。日志中的模型和版本字段应足以复现实验，又不暴露敏感输入。

## 50.28 指标设计

只看“请求命中率”不够。一条请求命中一个 block 与另一条请求命中几百个 blocks，在请求命中率统计里可能都只算一次。

建议同时观察：

| 指标 | 主要回答的问题 |
| --- | --- |
| hit request 数 / lookup request 数 | 有多少请求至少复用了一个 block |
| hit tokens / queried prompt tokens | 实际跳过了多少 prompt 计算 |
| suffix prefill tokens | 命中后仍然需要处理多少输入 |
| prefix lookup latency | 找缓存本身花了多少时间 |
| cache-resident blocks、活动引用 blocks、free blocks | 缓存是否挤占可调度容量 |
| eviction 次数和被淘汰 token 数 | 命中机会是否被容量压力快速清除 |
| cache-hit 与 cache-miss 的 TTFT、队列等待时间 | 命中后服务体验怎样变化，收益是否被排队抵消 |
| 吞吐、TPOT 与端到端延迟 | prefill 节省是否转化成系统整体收益 |

指标要按 workload、模型版本和缓存状态分组。记录冷启动、预热后和稳定期的结果；不能只展示热 cache 下的单个最快请求。若请求流量变化明显，还要同时看命中 token 比率与 KV block 占用，否则高 hit rate 可能只是以牺牲新请求 admission 为代价。

## 50.29 压测场景一：固定 system prompt

先验证最简单的情况：每个请求都带相同的 system prompt，只改变最后的用户问题。

做一组 cache 关闭和开启的对照，固定模型 revision、硬件、输入长度分布、输出长度、并发度和采样配置。分别测冷启动与缓存预热后的结果，并确认日志显示共享前缀对应的 token 确实命中。

预期是命中后少做相同前缀的 prefill；是否能明显降低 TTFT，要看前缀长度、队列、输出负载和系统瓶颈。这里不预设某个固定百分比。若 cache hit 很少，先确认 tokenization 后的 system prompt 是否完全一致、hash namespace 是否相同，以及前缀是否达到第一版的完整 block 边界。

## 50.30 压测场景二：长文档多问题

继续沿用本章开头的产品手册：多个请求读取同一份长文档，但问题不同。文档放在 prompt 前部，用户问题放在后部。这样每个请求的文档前缀可以命中，变化的提问部分仍由模型各自处理。

本组实验要同时检查收益和容量：

- 文档前缀的 hit tokens 是否显著高于短 system prompt 场景。
- suffix prefill、TTFT 与排队时间是否发生预期变化。
- cache-resident blocks 与活动 blocks 的比例如何变化。
- 新请求需要 blocks 时，cache eviction 是否能及时腾出空间。
- 多租户、LoRA 或文档版本切换后，是否按预期隔离或失效。

若 hit token 比率很高，但 TTFT 没有改善，检查队列等待、模型执行瓶颈和 cache lookup 成本；若 TTFT 改善而 TPOT 没变化，这符合“主要减少 prefill 工作”的机制预期。不能只看缓存命中数字就宣称整个 serving system 加速。

## 50.31 压测场景三：低复用随机 prompt

再用随机生成、几乎没有共同前缀的 prompts 做对照。这个场景用来观察 cache lookup、hash、引用更新和淘汰管理的代价。

重点看：

- 大部分请求是否确实 miss，而不是数据生成器无意中保留了固定开头。
- cache index 与 LRU 操作耗时是否可见。
- cache 频繁注册后是否立刻被淘汰，产生无效 churn。
- cache-held blocks 是否让普通请求更常等待分配空间。
- 与关闭 cache 相比，队列时间、TTFT、吞吐和内存可用量如何变化。

若这一类请求占主导，缓存的命中收益可能不足以覆盖查找与管理成本。是否关闭缓存或调整保留策略，应由目标 workload 的压测结果决定；不能从固定 system prompt 场景外推“缓存必然更快”。

## 50.32 常见 bug

| 现象 | 常见原因 | 修复方向 |
| --- | --- | --- |
| 只匹配了相同当前 block，却复用了错误 KV | key 没带父前缀，或 namespace 漏了会改变 KV 的信息 | 让每块 key 依赖完整前缀，并补模型、adapter、输入模式等身份 |
| 前缀中间不相同，后面的块仍被复用 | 查找逻辑跳过第一个 miss，尝试寻找任意相同块 | 遇到首个 miss 立即停止；只复用开头连续前缀 |
| 新请求 prompt 少算或重复计算了一段 | block table、命中 token 数和 BatchBuilder 的输入起点不一致 | 用同一份完整 token 序列核对查找结果、table 与 num-computed progress |
| 刚注册的 block 被读到旧 KV 或半写入 KV | KV forward 尚未完成就发布 cache entry | 等 KV 写入和调度同步点完成，再登记完整 block |
| 共享请求互相覆盖 KV | 共享了可变的半块，或没有 copy-on-write/写保护 | 第一版只共享 full blocks；若扩大粒度，要先实现写隔离 |
| 请求结束后其他请求突然失败 | 释放时按物理 block 全局清理，没有只释放本请求的引用 | 逐 request block table 释放活动引用，cache 引用另行管理 |
| 负载一高就没有可用 block | 缓存持有太多空间，或只淘汰有活动引用的 block | 统计可淘汰 cache-only blocks；保留 admission、等待或后续 preemption 方案 |
| 全 prompt 命中后无法采样，或首 token 错误 | 只复用了 KV，却没有计算最后 prompt 位置 logits | 留出末 token 所在的可计算路径，或实现经验证的 logits 复用 |
| 文本看起来相同却频繁 miss | tokenization、模板、模型、LoRA、salt 或媒体身份不同 | 对比 token IDs 与 namespace 字段，不以原始文本肉眼判断 |

排查 cache bug 时，先打印一条合成请求的 token IDs、block 边界、parent key 链和请求 block table。确认顺序和拥有关系后，再看性能数据。不要为方便诊断而把真实用户 prompt 或媒体内容输出到普通日志。

## 50.33 面试高频问题

**问：Prefix cache 到底缓存了什么？**

缓存的是某个精确 token 前缀已经算出的 KV blocks。它省掉这部分重复 prefill；新请求仍需计算未命中 suffix，并按自己的采样配置生成答案。

**问：为什么要按最长前缀查，遇到一个 miss 就停？**

因为后续 token 的 KV 受前面整个上下文影响。某处 token 不同，后面的 KV 即使局部 token 一样也不是同一份状态，不能跳过差异去拼接旧块。

**问：hash 里为什么要有 parent hash？**

单独看当前 block 的 token IDs 不能说明这些 token 是接在什么上下文后面。parent hash 把之前的 token 前缀串进后续 block 的身份里。

**问：Cache hit 为什么不能直接返回答案？**

prefix cache 没有保存答案；它只是让模型不用重复计算输入的一部分。若想直接返回旧答案，那是 result cache 或 semantic cache，必须另行评估请求 key、权限、时效和近似匹配正确性。

**问：Prefix cache 对 TPOT 有什么影响？**

主要省的是重复 prefill，因此更直接影响 prefill 工作量和 TTFT。decode 仍要逐步生成后续 token；系统端到端指标受排队、batching 和资源分配影响，需在目标 workload 上测。

**问：全 prompt 命中后，为什么还要运行一个 token？**

如果缓存只保存 KV，不保存能用于采样的最后位置 logits，engine 仍要执行最后 prompt token，才能得到首个输出 token 的分布。按 block 对齐的实现可能要重算整个末尾 block。

## 50.34 标准回答模板

可以用“场景—身份—查找—状态—取舍”组织回答：

> 我会先找重复前缀明显的 workload，例如同一份系统提示或长文档被多次提问。教学实现建立在 paged KV cache 上，按 token IDs 把 prompt 切成完整 blocks。每个 block 的 key 同时依赖它自身 token、父前缀和会改变 KV 的 namespace 信息；新请求从第一个 block 开始连续查找，遇到首个 miss 就停止。命中的 blocks 加入 request block table 并增加活动引用，scheduler 只对 suffix 做 prefill，但 admission 仍按完整 KV 占用计算。block 完整且 KV 已写完后才登记；请求结束释放活动引用，cache eviction 再释放缓存引用。收益主要是少做重复 prefill，通常应从 hit tokens、TTFT、队列时间和 KV 占用一起测，而不是把命中率直接当成整体加速。多租户、LoRA、多模态以及全 prompt hit 都需要正确的身份和 logits 处理。

接着用当前项目或目标 runtime 的具体 release 说明数据结构。不要说“所有框架都用同一种 hash”或“命中就一定降低端到端延迟”。若面试官追问性能，先问模型、硬件、prompt 长度与分布、并发度、缓存预热状态和测量边界，再说明怎样做对照实验。

## 50.35 小练习

1. **手工走一遍 lookup**：block size 取 4。已有请求的前缀 token IDs 是 10–21，cache 中已有三个完整 blocks。新请求是相同的 12 个 token 加一个新问题 token。写出命中的 block 数、request block table 的开头、suffix 的起点，以及需要运行模型的 token。
2. **制造一个 miss**：把第 6 个 token 改掉，其余后续 token 保持不变。找出在哪个 block 首次 miss，解释为什么不能复用后面的旧 blocks。
3. **设计 cache identity**：分别给普通文本、LoRA 请求和图片请求列出 key 应包含的内容；说明哪些设置变化后必须换 namespace。
4. **处理全 prompt hit**：prompt 长度恰好是 block size 的两倍。若你的 cache 只存 KV 并只共享完整 blocks，设计一条能生成第一个输出 token 的安全路径，并说明它重算了什么。
5. **写压测方案**：分别设计固定 system prompt、长文档多问题和随机 prompt 三组负载，列出缓存开关、预热阶段、输入输出长度、并发与报告指标。不得只报告请求命中率。
6. **面试追问**：假设 hit token 比例提高了，但 p95 TTFT 反而变差。给出三个可验证原因，例如 cache block 挤占 admission、queue wait 上升或 lookup/eviction 开销，并说明分别要看什么日志或指标。

## 50.36 本章总结

Prefix cache 是建在 KV cache 之上的精确状态复用：它让新请求共享已经算过的前缀 blocks，减少重复 prefill；它不理解语义，也不保存最终答案。Paged block table 提供了共享物理块的入口，parent-linked key 保障前缀上下文一致，引用与淘汰保障块不会在仍被使用时回收。

落地实现时要同时处理三件事：算对命中边界，让 scheduler 只提交 suffix 但仍为完整请求预留 KV；保证身份、引用、注册和释放顺序一致；用 workload 评估计算节省是否值得它占用的显存和管理成本。全 prompt hit、模型/adapter 切换、租户隔离和多模态输入都要按真实输出契约与目标版本验证。

## 50.37 研究证据记录

- 本轮来源、版本、支持范围和未验证边界见[研究记录](../../research/book-24-llm-inference-engine/book24-prefix-cache-evidence-2026-12-09.md)。

## 本章面试题

**Q1：Prefix Cache 与 Prompt Cache 在实现上分别缓存什么？**
回答要点：Prefix Cache 通常按 token 前缀/块共享 KV/prefill 计算结果；Prompt Cache/结果缓存可能缓存请求级输出/模板/嵌入/检索结果或 KV prompt cache 命名依框架；需看具体框架/版本；对象/键/粒度/失效/一致/权限/成本/收益不同，不能混成同一缓存。

**Q2：实现 Prefix Cache 需要哪些数据结构/接口？**
回答要点：块/前缀 hash 表/树/索引/块表/引用计数/共享/COW/空闲块/淘汰/TTL/权限/版本；lookup/match/insert/allocate/share/free/evict/clear；请求 token/模型/权重/tokenizer/模板/位置/精度/上下文的键；和调度/KV/块/流/取消/指标/安全接口。

**Q3：Prefix Cache 的键/哈希/匹配/冲突怎样设计？**
回答要点：键包含模型/版本/权重/tokenizer/模板/位置编码/精度/注意力/上下文/系统提示/工具/多模态/租户/权限前缀 token/块哈希；长度/边界/块大小/哈希算法/碰撞/校验/前缀树/最长匹配；不把易变/用户/工具/TTL 内容误共享；测试/冲突/失效/安全。

**Q4：实现 Prompt/结果缓存与 Prefix KV 缓存有什么不同？**
回答要点：Prefix KV 缓存计算中间 KV/需块/模型/内核/位置/共享/COW；Prompt 结果缓存保存最终文本/请求 key/参数/模型/模板/用户/租户/权限/时间/TTL/校验/语义/检索；副作用/工具/多轮/个性化/时效/隐私/安全风险更高；需正确性/来源/验证/隔离/失效/回滚。

**Q5：Prefix Cache 的共享/COW/引用/释放/淘汰怎样实现？**
回答要点：块/节点 refcount/共享只读/COW 新块或复制/更新块表；超容量/TTL/LRU/LFU/优先级/租户/淘汰/驱逐/清理/延迟回收；请求结束/取消/失败释放引用；并发锁/原子/回收竞态/泄漏/悬空/块覆盖；前缀块一致/版本/权限/删除传播。

**Q6：Prefix Cache 如何与调度/连续批/抢占/PD 交互？**
回答要点：调度看命中/共享块/可用块/KV/请求优先级/公平/准入/缓存容量/长前缀/热点；continuous 动态请求/释放；抢占 swap/recompute/释放会丢/保留缓存；PD/多实例/共享缓存/传输；缓存命中/调度/公平/延迟/成本权衡；测试/监控/回滚。

**Q7：Prefix Cache 的正确性/隔离/安全风险与验证？**
回答要点：键漏模型/版本/租户/权限/位置/模板→错/越权/旧/注入；共享块跨租户/模型/用户；侧信道/缓存污染/前缀注入/结果泄漏；删除/撤销/失效；验证：同/不同前缀、模型/版本、权限、租户、位置、模板、COW/释放/泄漏；安全/审计/隔离/加密。

**Q8：怎样评估 Prefix Cache 的命中/性能/成本？**
回答要点：固定模型/负载/前缀/长度/并发/多轮/用户/模型/版本，测命中率/共享块/节省 prefill/KV/显存/延迟/TTFT/TPOT/吞吐/成本/失败/公平；冷/热/失效/驱逐/容量/块大小/调度；关闭缓存对照；命中高但管理/公平/风险/质量/安全；记录/复现/边界。

**Q9：Prefix/Prompt Cache 的失效/更新/删除/合规怎样做？**
回答要点：模型/版本/模板/工具/位置/精度/权限/租户/时间/TTL/容量/内容变化/用户删除/合规要求触发失效/清除/版本；块/树/索引/副本/缓存/磁盘/远端/日志；删除传播/回执/审计；旧缓存不能服务新版本/越权/已删数据；回滚/演练/安全。

**Q10：面试中怎样设计/讲清 Prefix Cache？**
回答要点：先区分 Prefix KV 与 Prompt/结果缓存；说明对象/键/匹配/共享/COW/引用/释放/淘汰/容量/调度/失效/隔离/安全；给收益/成本/何时有效/如何测/回滚；结合实际框架（vLLM/SGLang Radix）实现/版本；不把 prefix cache 当万能/语义缓存当精确。
