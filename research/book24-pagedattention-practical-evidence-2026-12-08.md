# 第二十四册：PagedAttention 分块管理与替代路线证据

## 研究问题与范围

- 检索日期：2026-12-08。
- 主题：PagedAttention 中逻辑 KV block、物理 KV block、block table、请求增长/回收、attention kernel 访问、block size 取舍、prefix sharing；并与 vAttention 的虚拟内存路线区分。
- 检索词：`PagedAttention block table KV cache tutorial`、`vLLM paged attention block size fragmentation`、`vAttention CUDA virtual memory KV cache`、`PagedAttention course lecture notes`、`CUDA virtual memory reserve map`。
- 目标读者问题：初学者如何跟踪一个请求的 cache 从逻辑 token 位置落到 GPU 物理 block，并据此说明收益、成本与版本边界。
- 未 checkout 指定 vLLM release，也未运行 CUDA、模型或 benchmark；所有实现观察限于明确标注的论文、官方文档或页面版本。

## 可支持的判断

1. PagedAttention 论文将请求 KV 表示为按逻辑顺序填充的固定大小 block，并用 per-request block table 记录逻辑到物理 KV block 的对应。请求 cache 增长时，只有既有块不足才增加物理块；attention 执行沿逻辑块访问此前 cache；请求完成后可释放其不再需要的块。见论文第 4.2–4.3 节及 Figure 6–7。
2. block size 存在实际取舍。论文指出块太小可能影响读取 KV 的 GPU 并行利用；块太大则增加内部空位、降低共享概率。论文的特定 trace 与配置结果不能推导为当前 release 的默认最佳值。
3. PagedAttention 的访问路径需要 block manager 与 attention kernel 配合：前者维护物理块和逻辑映射，后者必须能读取非连续 block layout。该设计不改变 attention 的目标计算；它改变 cache 的存放和读取路径。
4. block-based cache 为共享前缀提供物理基础。vLLM 项目解释说明其设计使用引用关系和 copy-on-write 维护共享安全；当前 Automatic Prefix Caching 文档指出，普通 KV block 路径复用 prompt 起始处最长的完整匹配 blocks，一个不匹配 token 会影响该位置及后续块的命中。混合状态模型另有对齐规则，不能把普通 KV 规则外推到所有 cache 类型。
5. vAttention 是另一种动态物理显存管理研究路线：保留连续虚拟 cache 地址，通过 CUDA VMM 分开申请虚拟地址和物理 backing，再把后者映射到前者。CUDA VMM 文档区分地址预留、物理分配、映射与访问权限。ASPLOS 2025 论文讨论了 VMM 操作时延、映射粒度等系统挑战及其实现内的应对；这不证明任意 GPU、CUDA/runtime 或服务框架都能直接使用，也不足以推出对所有 workload 的性能优劣。

## 来源、用途与边界

| 来源 | 日期/版本 | 支持范围 | 使用边界 |
| --- | --- | --- | --- |
| [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | Kwon et al., SOSP 2023；2026-12-08 复核 PDF 第 4.2–4.3、7.2 节 | block table、按需增长、kernel 访问、请求释放、block size 与实验设计 | 论文结果只适用其模型、硬件、baseline、trace 和版本；正文未引用其吞吐倍数 |
| [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm-project.github.io/2023/06/20/vllm.html) | vLLM 项目博客，2023-06-20；2026-12-08 复核 | 面向工程师的 block 映射图示、按需分配、共享与引用/copy-on-write解释 | 历史项目说明，不代表当前每个 release 的内部类名和策略 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | 检索时 `latest`；2026-12-08 | 当前文档中普通 KV block 的最长完整前缀匹配与模型专属边界 | `latest` 会变；混合 cache 类型不能简单套用普通 KV 规则 |
| [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://doi.org/10.1145/3669940.3707256) | Prabhu et al., ASPLOS 2025；2026-12-08 复核论文 | CUDA VMM 路线、连续虚拟视图、动态物理映射以及论文报告的系统限制 | 论文实现与评估有硬件、CUDA、改动和 workload 条件；本文不做跨系统性能排名 |
| [CUDA Programming Guide: Virtual Memory Management](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html) | CUDA 13.1 文档；2026-12-08 | 虚拟地址预留、物理 allocation、映射、访问权限与回收的 API 概念 | 特定文档版本；不等于 vAttention 可被任意应用直接采用 |
| [KV Cache Management: PagedAttention](https://www.csl.cornell.edu/courses/ece4950fa26/pdf/lecture19.pdf) | Cornell ECE 4950, Fall 2026 lecture 19；2026-12-08 | 课程中使用小 block-size 的映射图和 allocation 讲法 | 教学组织参考，不单独支持实现或性能主张 |
| [The pantry of pigeonholes: PagedAttention and the vLLM block manager](https://blog.lo0.es/en/posts/pagedattention-vllm-block-manager/) | José Manuel Román，2026-06-08；2026-12-08 复核 | 解释 allocator、block table、scheduler 和前缀共享怎样衔接；提供实践阅读路线 | 文中若干参数、性能比例与平台数字未作为本章事实；只将与原论文/官方文档一致的机制解释作为教学线索 |

## 不纳入的主张

- 未将论文中的 `2–4×` 吞吐、项目博客中的 `under 4%`、H100 例子或具体并发数写成通用结论。
- 未把某个版本的 block size 默认值写成长期固定配置。
- 未声称分页消除了所有显存碎片、使 attention 访问没有代价，或自动提高任意 workload 吞吐。
- 未据 vAttention 论文结果断言它已普遍部署、无条件比 PagedAttention 更快或无需 runtime/kernel 工程配合。
- 操作系统分页只作为逻辑到物理映射的类比；GPU KV block table 不等同于系统页表或磁盘换页。
