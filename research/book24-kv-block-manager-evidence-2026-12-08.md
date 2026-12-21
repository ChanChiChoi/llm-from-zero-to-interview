# 第二十四册：KV Cache Block Manager 的状态与实现证据

## 研究问题与范围

- 检索日期：2026-12-08。
- 主题：最小 KV block allocator 的状态、分配前容量检查、prefill/decode 扩展、有效 cache 长度提交、共享引用释放、失败路径、scheduler 资源边界与可观测指标。
- 检索词：`vLLM KVCacheManager allocate_slots free block IDs`、`vLLM KV cache preemption recompute v0.32`、`block manager request lifecycle course notes`、`KV cache allocator safety block table double free`。
- 读者问题：如何实现一个小型 allocator，并能解释它和模型写入、scheduler、kernel、prefix cache 及释放/抢占策略的边界。
- 未 checkout vLLM 源码；官方方法名仅描述所引文档版本。教学 allocator 的状态与代码是本书简化设计，不声称与 vLLM 内部结构等价。

## 可支持的判断

1. vLLM v0.32.0 V1 的 `KVCacheManager` 文档暴露了按新 token 申请 slots、按 request 获取 block IDs、释放请求 blocks、读取 cache usage 和 prefix-cache 统计等职责；真实实现比只有 free list 的教学 allocator 多出 cache lookup、KV cache group、lookahead/speculative tokens、offload/connector 和 eviction 等状态。
2. 同一版本的 Optimization and Tuning 文档把 KV cache 容量与 preemption 联系起来，并指出 V1 默认 preemption mode 为 `RECOMPUTE`。这是 v0.32.0 V1 的版本事实；不应推断为所有历史版本、其他 runtime 或 Block Manager 自身的决策。
3. PagedAttention 论文描述的 block manager 维护逻辑到物理映射和请求 cache 生命周期；新的物理块按请求增长所需分配，完成后可释放。块大小、请求长度和具体 sharing policy 会改变内存与 kernel 代价。
4. 对共享前缀而言，引用状态决定何时能回收一个物理块。普通 KV block 的前缀缓存按完整匹配块处理；半块分叉的 COW 是教学上解释共享写隔离的机制，不代表所有 runtime 的相同 API/策略。
5. 2026-11 提交的 KVGuard arXiv 预印本把 double-free、use-after-free、out-of-bounds、uninitialized read 和 permission violation 列为 KV block 管理可能出现的安全问题，并强调 CPU allocation、block table 和 GPU lookup 都需要一致性检查。该来源是预印本研究，不作为行业标准或已部署事实。
6. 对最小 allocator，先确认新请求所需 blocks 是否足够，再一次性更新 free pool 与 request table，可避免容量不足时留下半分配状态。实际执行还必须区分“已有可写容量”与“KV 已成功写入”，只在对应执行成功后推进有效 cache 长度；这属于本书的教学接口设计，不是引用某一框架的 API 保证。
7. CUDA asynchronous execution 文档说明 kernel/异步操作可能在 host 调用返回后继续执行；vLLM 检索时的 `latest` V1 scheduler API 将“GPU step 仍可能写 block”作为延迟归还 KV blocks 的理由。request 取消或终态清理必须尊重目标 runtime 的设备执行完成边界。

## 来源、用途与边界

| 来源 | 日期/版本 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [PagedAttention: Efficient Memory Management for LLM Serving](https://arxiv.org/abs/2309.06180) | Kwon et al., SOSP 2023；2026-12-08 复核 | block table、按需分配、迭代请求 cache 与物理块管理 | 论文系统/实验特定；本章不引用论文吞吐倍数 |
| [vLLM KVCacheManager API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_manager/) | v0.32.0；2026-12-08 | `allocate_slots`、`free`、block ID 查询、usage 与 prefix-cache 相关公开职责 | 只说明该版本公开文档；方法签名和内部状态会变化 |
| [vLLM Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/) | v0.32.0；2026-12-08 | KV 容量、preemption 与 V1 `RECOMPUTE` 默认策略 | 版本与 V1 范围内；不代表普遍策略或所有环境效果 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | 检索时 `latest`；2026-12-08 | 前缀缓存块生命周期、普通 KV 的完整块命中与混合 cache 的特定边界 | `latest` 会变化；不是所有模型路径都采用完全相同规则 |
| [CUDA Programming Guide: Asynchronous Execution](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html) | CUDA 13.4.3 文档；2026-12-08 | host 返回与 GPU 异步操作完成之间的同步边界 | 解释 CUDA 执行语义，不规定某个 serving engine 的 block free policy |
| [vLLM Scheduler API](https://docs.vllm.ai/en/latest/api/vllm/v1/core/sched/scheduler/) | 检索时 `latest`；2026-12-08 | in-flight GPU step 仍可能写入时延迟返回请求 blocks | 文档随 release 演进；具体 fence/deferred free 逻辑需核对目标版本 |
| [KVGuard: A KV Cache Safety Checker for LLM Serving Systems](https://arxiv.org/abs/2611.06138) | Cheong et al., arXiv:2611.06138v1，2026-11-04 | 近期研究提出的 KV block table/allocator 安全错误类别 | 预印本；不能据此说所有 serving 系统存在相同漏洞或已完成同行评审 |
| [Modern LLMs, Module 10: KV Caches and Efficient Inference](https://vladkulikov.com/courses/modern-llms/module-10/) | Vlad Kulikov，edition 2026-10-25；2026-12-08 复核 | 从状态/容量关系进入，再走向 paged allocation、prefix reuse 的教学路线；明确区分教学值与 benchmark | 课程组织样本，不证明某讲法对所有读者有效 |
| [vLLM internals, LLM and VLM course](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html) | 课程页面，记录 v0.32.0 细节；2026-12-08 复核 | scheduler step、block manager 与请求清理的执行路径 | 教学材料而非框架规范；实现事实以官方固定版本文档/源码为准 |
| [The pantry of pigeonholes: PagedAttention and the vLLM block manager](https://blog.lo0.es/en/posts/pagedattention-vllm-block-manager/) | José Manuel Román，2026-06-08；2026-12-08 复核 | 解释 block manager 与 scheduler、prefix cache、kernel 的工程关系 | 文中数值和调参结论未作为通用事实；只采用与论文/官方文档相符的机制说明 |

## 不纳入的主张

- 没有将 free block pool 的空闲数等同于整张 GPU 的空闲显存；两者受预留预算、权重、workspace、其他进程和 cache layout 影响。
- 没有把“释放请求 block”与“prefix cache eviction”“换到 CPU/远端”“抢占后重算”混为同一个操作。
- 没有把 `ref_count`/free deque 的教学数据结构写成 vLLM 当前内部唯一实现。
- 没有运行教学代码、vLLM、模型或 benchmark；未使用任何本地性能数据。
