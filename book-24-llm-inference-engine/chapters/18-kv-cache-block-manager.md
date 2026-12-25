# 第 18 章：KV Cache Block Manager

上一章已经把 A 请求的逻辑 block 映射到物理显存。本章继续追踪这些物理块的生命周期：谁把空闲块交给请求，何时确认 K/V 已经写好，请求失败或结束后怎样归还？

这里的主角是 **KV Cache Block Manager**。它管理 block 的编号、请求映射、有效长度和引用关系；模型 worker 才负责计算并写入 K/V，scheduler 才决定本轮运行哪些请求。三者要配合，但不能把它们的职责混为一谈。

## 18.0 本讲范围与资料

本章用单进程、单个物理 block 池的教学版 allocator，说明分配、扩展、共享和释放时需要维护哪些状态。代码只管理元数据，不存放真实 GPU 张量；它用来理解边界和不变量，不等于生产级 vLLM 实现。

资料入口：

- [PagedAttention 论文（SOSP 2023）](https://arxiv.org/abs/2309.06180)：逻辑/物理 block、block manager 和请求生成时的分配轨迹。
- [vLLM v0.32.0 `KVCacheManager` API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_manager/)：该版本公开的 slots 分配、block 查询、释放和 usage 职责。
- [vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)：KV cache 容量和 V1 抢占策略的版本化说明。
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)：前缀复用、块生命周期和模型路径边界。
- [CUDA Asynchronous Execution](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html)：理解 kernel 提交与设备工作完成之间的同步边界。
- [KVGuard: A KV Cache Safety Checker for LLM Serving Systems](https://arxiv.org/abs/2611.06138)：2026 年提交的预印本，讨论 block table 与 cache 生命周期的安全错误类别。
- [Modern LLMs 第十模块](https://vladkulikov.com/courses/modern-llms/module-10/)和 [vLLM internals 课程](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html)：用请求路径讲清 cache、scheduler 和 block manager 的课程材料。

`v0.32.0` 与 `latest` 文档描述的是各自检索时的版本，不保证类名、签名和策略以后不变。本章先讲稳定的管理责任，再用带版本号的文档说明真实框架如何展开这些责任。

## 18.1 为什么需要 Block Manager

PagedAttention 让一条请求的 KV 可以分散在多个物理 block 中。接下来必须有人回答：

- A 需要更多空间时，空闲池里还有没有足够的块？
- A 当前的逻辑 block 对应哪些物理块？
- 模型还在使用某块时，其他请求能不能拿走？
- A 结束、取消或失败后，哪些块能交给 B？
- A、B 共享前缀时，一条请求结束是否就能释放共享块？

这些是 **Block Manager** 要维护的资源账。它不决定 A 是否比 B 优先，也不运行 attention；它提供容量检查、block table、分配、共享引用和释放能力。scheduler 根据资源情况决定接纳、等待或抢占，GPU worker 根据 block table 执行模型计算。

先把边界记住：**manager 管“哪里有空间、谁持有空间”；scheduler 管“谁现在运行”；kernel 管“怎样按映射读写 K/V”。**

## 18.2 最小 Block Manager 的数据结构

先设一个教学 block 池：物理块编号从 0 到 5，每块放 4 个 token 位置。manager 需要记录四类状态：

| 状态 | 用途 |
| --- | --- |
| `free_blocks` | 还没有请求引用、可以分配的物理块 |
| `block_tables` | 每个 request ID 对应的逻辑到物理 block 顺序表 |
| `cache_lengths` | 每个请求已经成功写入并可读的 KV token 数 |
| `ref_counts` | 每个物理块当前被多少 request table 引用 |

一个容易漏掉的区别：**table 容量不等于有效 cache 长度。**如果请求已申请两个 block，就有八个位置的容量；但模型可能只成功写入了六个 token 的 K/V。后续 attention 只能读取已写好的位置，不能把“已经分配”当成“已经计算”。

下面是一个单池、单 owner 的教学实现。共享只允许在完整 block 边界发生；它不覆盖多 GPU、异步 offload、不同 KV cache group 或生产版 prefix cache。

> 代码状态：静态审阅，未运行。它维护 block 元数据，不分配真实 GPU tensor。假设所有 manager 修改都由同一个 scheduler/engine owner 串行调用；多线程或多 worker 需另行设计同步。

```python
from collections import deque


class KVBlockManager:
    def __init__(self, num_blocks, block_size):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")

        self.block_size = block_size
        self.free_blocks = deque(range(num_blocks))
        self.block_tables = {}
        self.cache_lengths = {}
        self.ref_counts = [0 for _ in range(num_blocks)]

    def required_blocks(self, token_count):
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        return (token_count + self.block_size - 1) // self.block_size

    def ensure_capacity(self, request_id, target_tokens):
        """Reserve enough blocks; return False without partial allocation."""
        needed = self.required_blocks(target_tokens)
        current_length = self.cache_lengths.get(request_id, 0)
        if target_tokens < current_length:
            raise ValueError("capacity target cannot shrink committed cache")

        table = self.block_tables.get(request_id, [])
        missing = needed - len(table)
        if missing > len(self.free_blocks):
            return False

        if request_id not in self.block_tables:
            self.block_tables[request_id] = table
            self.cache_lengths[request_id] = 0

        for _ in range(max(0, missing)):
            block_id = self.free_blocks.popleft()
            table.append(block_id)
            self.ref_counts[block_id] += 1

        return True

    def commit_length(self, request_id, valid_tokens):
        """Call only after the worker successfully wrote these KV entries."""
        if request_id not in self.block_tables:
            raise KeyError(request_id)

        old_length = self.cache_lengths[request_id]
        capacity = len(self.block_tables[request_id]) * self.block_size
        if valid_tokens < old_length or valid_tokens > capacity:
            raise ValueError("valid cache length is outside the reserved range")

        self.cache_lengths[request_id] = valid_tokens

    def fork_full_prefix(self, source_id, target_id, shared_blocks):
        """Share only complete, already-computed prefix blocks."""
        if source_id not in self.block_tables:
            raise KeyError(source_id)
        if target_id in self.block_tables:
            raise ValueError("target request already exists")
        if shared_blocks < 0:
            raise ValueError("shared_blocks must be non-negative")

        source_table = self.block_tables[source_id]
        shared_tokens = shared_blocks * self.block_size
        if shared_blocks > len(source_table):
            raise ValueError("source does not own that many blocks")
        if shared_tokens > self.cache_lengths[source_id]:
            raise ValueError("cannot share tokens that are not committed")

        shared_table = source_table[:shared_blocks]
        self.block_tables[target_id] = shared_table
        self.cache_lengths[target_id] = shared_tokens
        for block_id in shared_table:
            self.ref_counts[block_id] += 1

    def release(self, request_id):
        """Drop one request's references and return unshared blocks to the pool."""
        table = self.block_tables.get(request_id)
        if table is None:
            return  # makes repeated cleanup harmless
        if any(self.ref_counts[block_id] <= 0 for block_id in table):
            raise RuntimeError("block reference count is inconsistent")

        self.block_tables.pop(request_id)
        self.cache_lengths.pop(request_id)
        for block_id in table:
            self.ref_counts[block_id] -= 1
            if self.ref_counts[block_id] == 0:
                self.free_blocks.append(block_id)
```

代码里有意分开 `ensure_capacity` 和 `commit_length`：前者只保证能放下，后者只在 worker 成功写出 K/V 后推进有效长度。若把两件事合成一次“token 数加一”，GPU forward 失败时就可能留下一个 manager 认为有效、实际却没有写好的 cache 位置。

## 18.3 Sequence 的 block table

假设请求 A 已有 10 个有效 cache token，每个 block 可放 4 个位置。它需要三个物理块，例如 `[5, 1, 4]`：

| A 的逻辑块 | 对应物理块 | 已写入的 token 位置 |
| --- | ---: | --- |
| 逻辑块 0 | 5 | A 的第 0—3 个位置 |
| 逻辑块 1 | 1 | A 的第 4—7 个位置 |
| 逻辑块 2 | 4 | A 的第 8—9 个位置；后两个位置尚未写入 |

manager 此时应同时记录：

```text
block_tables["A"] = [5, 1, 4]
cache_lengths["A"] = 10
```

`block_tables` 回答“逻辑顺序映射到哪些物理块”；`cache_lengths` 回答“其中有多少 token 的 K/V 已经成功计算”。attention kernel 读取历史时依据有效长度，不读取尾块中尚未写入的位置。

## 18.4 分配 blocks

每次分配前先算目标 cache 长度需要覆盖多少块，再和当前 table 的块数比较。代码里的 `required_blocks` 用整数向上取整；它只回答容量问题，不代表实际 K/V 已写入。

还是 A 的例子：block size 为 4，10 个 token 需要 3 个 block。若空闲池有 0、1、2、3、4、5，manager 可以取其中三个，例如 5、1、4，并写入 A 的 table。物理编号不用连续。

分配函数先检查整个缺口：

1. 若请求已有足够 block，直接成功，不改状态。
2. 若缺口大于空闲池容量，返回失败，free list、table 和引用计数都不变化。
3. 若容量足够，再一次性取出所需物理块，追加映射并更新引用计数。

这就是代码中“失败不做半分配”的目的。scheduler 可以收到失败结果后让请求继续等待或按策略处理；manager 本身不擅自挑选另一个运行请求来抢占。

实际 vLLM v0.32.0 的 `KVCacheManager.allocate_slots` 接收 request、待处理 token 和 cache 相关状态，职责比本章 `ensure_capacity` 更广；本章代码不能直接替换 vLLM API。[vLLM v0.32.0 `KVCacheManager` 文档](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_manager/)列出了该版本的分配、查询和释放入口。

## 18.5 Prefill 时如何分配

prefill 开始前，engine 已经知道 tokenizer 产生的 prompt token 数。最小流程是：

1. scheduler 询问 manager：为这条 prompt 的 cache 预留空间是否成功？
2. 如果失败，请求留在等待队列，不把它当成已经运行。
3. 如果成功，worker 计算 prompt 并写入 K/V。
4. worker 成功后，manager 才把 `cache_lengths[request_id]` 提交为 prompt 的有效长度。

以 6 个 prompt token、每块 4 个位置为例，A 先拿到两个 block；prefill 成功后，长度才提交为 6。第二个 block 有两个位置的容量，但那两个位置还不是有效 cache。

如果 prefill 失败，engine 必须有明确收尾：释放这条请求已预留的 blocks，或在可安全重试时保留容量并确保有效长度仍是旧值。不能只把 request Python 对象删掉，却让 manager 继续认为它占着物理块。

真实系统还可能先查 prefix cache、复用已计算的前缀 block，或把长 prompt 切成多个 prefill chunk。这些会改变本轮要分配多少 block 和何时提交有效长度，不在本节最小实现范围内。

## 18.6 Decode 时如何扩展

decode 阶段每次要为新写入的 K/V 留出位置。如果当前尾 block 还有空位，继续用它；写满之后，manager 才需要再分配一个物理块。

例如 A 当前有效长度是 10，已有三个 block、容量 12。接下来的两个 cache 位置仍可写入尾 block；再下一个位置需要第四个 block。最小调用顺序是：

```text
目标有效长度 = 当前有效长度 + 本轮将写入 cache 的 token 数
ensure_capacity(request_id, 目标有效长度)
worker 执行并写 K/V
commit_length(request_id, 目标有效长度)  # 仅在成功后
```

如果 `ensure_capacity` 返回失败，不能继续让 worker 写入一个没有物理位置的 token。scheduler 要决定让它等待、限制准入或处理运行中请求；“是否抢占谁”是调度策略，不属于这个 allocator 方法。

如果 worker 在写入时失败，`cache_lengths` 不应提前增加。新增物理块可能仍暂时挂在 request table 上，之后可在重试时使用，或随整条请求释放；不能把未成功写入的位置交给 attention 当历史 K/V 读取。

## 18.7 释放 blocks

终态清理至少要覆盖正常完成、客户端取消、模型异常和 engine 失败。manager 释放的是请求对 block 的引用；真实 K/V tensor 是否清零、是否保留供 prefix cache 复用、何时能安全重用，取决于 runtime 的 cache policy 和执行同步边界。

共享块尤其需要引用计数。A、B 如果都引用物理块 1，`ref_counts[1]` 为 2：A 结束时减成 1，仍不能回收；B 也不再使用时减到 0，才进入本教学实现的空闲队列。

上面的 `release` 对未知 request ID 不再重复释放，这使重复 cleanup 不会把同一个物理块两次塞回空闲池。生产实现还需区分“可被新请求分配”和“保留为可复用 cache 条目”：vLLM v0.32.0 文档分别提供 request block free、prefix cache 记录和 eviction 相关入口，说明这些不是同一个动作。

## 18.8 block table 和 scheduler 的关系

manager 和 scheduler 通过资源结果协作：

| scheduler 需要知道 | manager 提供什么 |
| --- | --- |
| 新请求本轮能否开始 prefill | 按这轮目标长度检查 slots 是否可分配 |
| decode 能否写入下一批 K/V | 当前 table 容量和新增 block 是否能取得 |
| 完成或取消后资源能否回收 | 引用计数与可回收 block 状态 |
| 缓存容量是否正在成为瓶颈 | block usage、空闲池和分配失败等观测 |

scheduler 还要遵守 token budget、运行请求上限、优先级和公平性；manager 不会从请求队列中决定谁先跑。反过来，scheduler 若完全不询问 manager，就可能把请求调入模型后才发现没有 cache 空间。

对一次“容量不足”的处理也要分清层次：manager 返回无法满足的分配结果；scheduler 才决定继续等待、拒绝、限制本轮，或按 runtime 策略抢占已有请求。

## 18.9 block 资源视角下的请求状态

manager 的状态应跟请求生命周期一起收敛：

| 请求阶段 | block manager 中的状态 |
| --- | --- |
| WAITING | 尚未成功取得运行所需的 cache blocks，或只保留少量可复用引用 |
| PREFILLING | prompt 所需容量已预留；有效长度仍按成功写入进度更新 |
| DECODING | request table 保留当前映射；每次增长前检查容量，成功写入后推进有效长度 |
| FINISHED / CANCELLED | worker 不再访问这些 blocks 后释放请求引用 |
| FAILED | 依据失败点重试或清理；不能遗留半提交长度或孤儿引用 |

取消请求不一定意味着 GPU 上正在执行的 kernel 立刻停止。CUDA 异步调用可以在设备操作完成前就返回；CUDA 文档要求在需要结果时同步确认完成。vLLM `latest` scheduler 文档也说明，当 in-flight GPU step 还可能写入请求 blocks 时，会延后把它们放回 block pool。manager 必须按目标 engine 的执行边界确认没有读写在途，再把 block 交给别的请求；否则新旧请求可能同时访问同一物理位置。[CUDA 异步执行文档](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html)和 [vLLM Scheduler API](https://docs.vllm.ai/en/latest/api/vllm/v1/core/sched/scheduler/)说明了这一同步与延迟释放边界。

2026 年提交的 [KVGuard 预印本](https://arxiv.org/abs/2611.06138)把 double-free、use-after-free、越界访问和未初始化读取等列为 KV cache 的安全错误类别。它是研究预印本，不是框架规范；对初学实现的直接提醒是检查：table 中的块是否仍由 manager 拥有、有效长度是否超过已分配容量、释放是否重复、尚未写入的位置是否可能被读。

## 18.10 block 内部偏移

attention kernel 最终需要把 token 位置变成物理块和块内位置。沿用 A 的 table `[5, 1, 4]`，block size 为 4：

| A 的 token 位置 | 逻辑块 | 块内位置 | table 给出的物理块 |
| ---: | ---: | ---: | ---: |
| 0—3 | 0 | 0—3 | 5 |
| 4—7 | 1 | 0—3 | 1 |
| 8—11 | 2 | 0—3 | 4 |

例如 token 位置 6 属于逻辑块 1 的块内位置 2；A 的 table 把逻辑块 1 映射到物理块 1。manager 维护这张表，kernel 按它读取或写入真实 K/V tensor。manager 不应该假装自己知道模型张量的所有维度或 kernel 的具体地址算法。

写入路径和读取路径要检查不同边界：读取只能访问已提交的有效长度；写入需要先有容量，再按执行成功结果更新长度。只检查 table 下标是否存在，无法证明那个位置已经有有效 K/V。

## 18.11 Copy-on-write 和 prefix sharing

完整前缀 block 可以被多条请求引用。比如 A 和 B 的前 8 个 token 完全相同、block size 为 4，它们可以各自 table 的前两项都指向相同的物理块；这两个块的引用计数各增加一次。

如果 B 后续 token 与 A 分叉，B 不能覆盖共享 block 中仍由 A 使用的内容。最小教学代码只允许共享完整 block，并从边界继续追加新块，所以不会改写共享前缀。若系统需要共享一个尚未填满的尾块，就要先复制该块再写入（copy-on-write），或采用其他明确的分叉策略。

前缀 cache 是否命中还取决于 token 内容、block 边界、模型状态和版本规则。block manager 提供引用与映射基础，不会凭文本语义相似就自动共享。vLLM 的 [Automatic Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)对普通 KV block 和 hybrid cache 的匹配边界分别说明。

## 18.12 Eviction 和 swapping 的直觉

“请求释放”“缓存逐出”“swap”和“抢占后重算”是不同动作：

- **释放请求引用**：请求终态，manager 把请求从使用者集合中移除。
- **eviction**：从可复用的 prefix cache 中移除一个缓存条目，让物理块可被新工作使用。
- **swap/offload**：把 K/V 数据迁到 CPU 或其他存储，需要额外容量、传输和恢复路径。
- **preemption + recompute**：scheduler 暂停一个运行请求并释放其 GPU blocks，之后重新计算所需 KV。

本章的最小 manager 只有 GPU block pool 和释放/复用；不实现 CPU/远端存储、缓存淘汰策略或重算。按检索时的 [vLLM v0.32.0 V1 调优文档](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)，该版本默认 preemption mode 是 `RECOMPUTE`。这是版本行为，不是所有 engine 都必须采取的策略。

## 18.13 常见 block manager 指标

先把 block 池本身的数字和整张 GPU 的显存数字分开。建议观察：

| 指标 | 能回答什么问题 |
| --- | --- |
| pool 总 block 数、free block 数和使用率 | manager 的池子是否接近耗尽 |
| 每请求 block 数与有效 token 长度 | 哪些请求的 cache 成本最大、尾块容量有多少 |
| 分配失败次数与失败时的 free 数 | 准入压力是否导致请求等待或调度退避 |
| 共享 block 数、引用计数与 prefix hit | 复用是否发生、引用是否最终归零 |
| 终态清理后的块回收数量 | 完成、取消和失败路径有没有遗漏 |
| preemption/recompute 次数 | 容量不足是否已影响延迟和重复计算 |

读指标时按证据缩小范围：

- free block 持续为零且 preemption 增加，优先核对 KV pool 配额、请求长度分布和活跃并发。
- GPU 看起来还有显存，但 manager pool 已满，先查启动时分给 KV pool 的容量和其他 runtime 保留；不要直接归因于分页 block 的外部碎片。
- 请求结束后 free 数没有相应恢复，沿取消/异常/正常完成三条 cleanup 路径查 request table 和引用计数。
- free blocks 充足但请求仍排队，继续查 scheduler token budget、请求上限和队列策略；不应把所有排队都算成 block 不够。

vLLM v0.32.0 `KVCacheManager` 文档提供 `usage` 和 prefix-cache 统计等入口，但每个指标的含义要按对应版本定义；整张 GPU 的 `memory_allocated` 不等同于 KV block pool usage。

## 18.14 和 MiniEngine 的差距

第九章教学路径用 Transformers `DynamicCache` 展示一条请求如何携带历史状态；MiniEngine 随后扩展到 batch、队列和简单 scheduler。那条路径主要帮助读者理解“模型 forward 如何延续 cache”。

本章 Block Manager 再向前一步，管理多条请求所需的物理资源和元数据：哪个 request 引用哪些 block、缓存长度已成功推进到哪里、空闲块如何重新分配。它与第十七章的映射机制相连，也为第十九章 continuous batching 的逐轮接入/退出提供 cache 资源基础。

真实 vLLM 不止维护一个 `deque` 和一个列表。v0.32.0 文档中的 `KVCacheManager` 还暴露 prefix-cache 查询、不同 KV cache group、调度 slots、释放和 cache usage 等接口；真实框架还需要与 scheduler、模型 worker、kernel layout 和不同 cache 类型配合。不能把这段教学实现冒充为生产组件。

## 18.15 常见误区

1. **Block Manager 只是 free list。** 空闲池之外还要跟踪请求映射、已计算长度、引用和所有终态清理。
2. **申请到 block 就等于 K/V 已经写入。** 分配只准备容量；worker 写入成功后才提交有效长度。
3. **请求结束后直接删除 Python 对象即可。** 物理块池不会因为对象被垃圾回收就自动更新；必须显式释放引用。
4. **`ref_count` 归一就一定可以释放。** 只有所有者和执行时序都安全后才可重用；生产 cache 还可能把零引用块留作 prefix cache。
5. **GPU 有空闲显存就一定有足够 block。** 实际 KV pool 的预算可能更小；反过来，池有空块也不表示其他 GPU 内存使用很低。
6. **manager 负责决定抢占谁。** 它返回资源结果；scheduler 按调度策略决定等待、拒绝或抢占。
7. **失败只会发生在正常完成之外。** 取消、prefill/decode 异常、worker 故障和重试都必须有一致的 cache cleanup。

## 18.16 面试追问

**问：Block Manager 负责什么？**

答题顺序：它管理物理 KV block 池和 request 到 block 的映射；预留容量、跟踪有效长度与引用、释放可复用 block。它不做模型 forward，也不选择调度优先级。

**问：为什么要分开“分配容量”和“提交 cache 长度”？**

答题顺序：先拿到物理空间，worker 才能写 K/V；只有执行成功后，新位置才是可读历史。若提前增加有效长度，forward 失败会让 attention 读到未初始化位置。

**问：prefill 和 decode 分别怎样调用 manager？**

答题顺序：prefill 前按 prompt 的待写入长度确保容量；decode 前按新增 token 确保尾块或新块；worker 成功写入后提交有效长度。容量失败交给 scheduler 按策略处理。

**问：两个请求共享前缀后如何释放？**

答题顺序：两个 request table 都引用同一物理块，引用计数增加；一条请求完成只减少一次引用，剩余引用还在时不归还 free pool；最后一个引用结束后才可回收。若分叉要写共享尾块，先复制或使用明确的分叉策略。

**问：free block 为零但 GPU 还显示有显存，怎么查？**

答题顺序：先分别确认实际 KV pool 容量和 GPU 总内存，再检查启动时的 KV 配额、已用/空闲 blocks、活跃请求长度和 cache group；不要只凭 `nvidia-smi` 判断 manager 有多少可分配块。

**问：manager、scheduler、kernel 如何配合？**

答题顺序：scheduler 选择本轮请求和 token 数；manager 检查并准备这些请求所需 slots，返回 block 映射；kernel 据映射读写 K/V；输出和终态再驱动长度提交或资源释放。容量不足时由 scheduler 决定后续调度动作。

## 18.17 小练习

1. block size 为 4，pool 里只有 3 个空闲块。A 需要 2 个，B 需要 2 个。依次提交分配后，逐项记录 free pool、两个 request table 和引用计数；确认 B 失败时没有留下半分配状态。
2. A 的 prompt 有 6 个 token。画出 prefill 前预留两个块、prefill 成功后的有效长度，以及再增长一个 token 时的状态变化。
3. 两个 request 共享两个完整 block。先结束 A，再结束 B；每一步写出两个 block 的引用计数和能否回到 free pool。
4. 模拟 worker 在 manager 预留新 block 后失败。说明为什么 `cache_lengths` 不应前进，以及选择重试或释放时要清理哪些状态。
5. 设计一组日志/指标，能区分 KV pool 耗尽、scheduler token budget 耗尽和 request cleanup 泄漏。
6. 阅读目标 vLLM release 的 `KVCacheManager` 文档，找出一次 slot 分配、一次 request free 和一个 cache usage 指标；记录 release，并说明它比本章教学版多维护了哪类状态。

## 18.18 本章小结

Block Manager 把 KV Cache 的物理 block 变成可分配、可追踪和可回收的资源。一个最小实现需要空闲池、request block table、有效 cache 长度和引用计数；容量不足时不应留下半分配状态，模型写入成功后才提交新长度，完成/失败/取消都要释放引用。

它与 scheduler、worker 和 attention kernel 分工不同：scheduler 选择运行工作，manager 准备 cache slots 并维护映射，worker/kernel 计算和读写 K/V。prefix sharing 还要求安全管理共享引用；eviction、swap 和抢占重算属于额外策略，不应与普通释放混为一谈。

下一章进入 Continuous Batching 与 iteration-level scheduling，沿等待队列和运行队列看 scheduler 如何在每轮选择请求，并把 token budget 与本章的 KV block 容量一起考虑。

## 本章面试题

**Q1：KV Cache Block Manager 的职责是什么？**
回答要点：管理 GPU/CPU/远端 KV 块池：allocate/free/映射/引用计数/共享/COW/复制/交换/回收/统计；与 scheduler 提供可用块/容让/失败/阻塞/抢占；按请求/逻辑块/物理槽位/块表/内容 hash/prefix；正确性/并发/释放/隔离/性能。

**Q2：Block allocator 怎样分配/回收/避免碎片？**
回答要点：固定大小块池/freelist/位图或队列/多尺寸/尾块/按需分配/引用计数/free list/批/预分配；分配失败→排队/抢占/拒绝/OOM；块归还/清理/防重复释放/泄漏/并发锁/线程安全；碎片/利用率/延迟。

**Q3：引用计数/COW 在 prefix cache/共享块中怎样工作？**
回答要点：共享块 refcount 增加；写新 token/分支若共享块只读→复制新块（COW）更新块表/refcount，写时不影响其他请求；释放减 refcount 到 0 才回收；prefix 识别/版本/权限/失效/并发；错误导致覆盖/泄漏/越权。

**Q4：Block Manager 怎样与 Scheduler 协作做抢占/换出？**
回答要点：Scheduler 需新块/容量不足→Block Manager 报告可用/拒绝/可回收；抢占牺牲请求→recompute/swap/释放/部分块；evict/prefix/优先级/公平/恢复成本；KV 块不足/批/长度/准入/拒绝/超时；进程内/GPU/CPU 迁移一致。

**Q5：为什么块大小/块表/碎片影响性能？**
回答要点：块表内存/查找/间接访问；块小表大/管理/kernel 碎片/共享粒度；块大浪费/共享粗/复制大；内外碎片/尾块/空闲/预留/并发碎片；gather/非连续/吞吐/延迟；需按模型/负载/硬件实测/调优。

**Q6：Block Manager 怎样处理请求取消/结束/异常/超时？**
回答要点：释放请求所有逻辑/物理块/减少 refcount/清理块表/缓存/临时/swap/遥测；取消/异常/部分输出/重试/资源泄漏；与引擎/调度/KV 读写/流一致，防已释放块仍读/被复用覆盖/幽灵请求；审计/监控。

**Q7：多 GPU/TP/PP/远端 KV 的 Block Manager 边界是什么？**
回答要点：每 GPU/层/头分片、TP 需一致的逻辑/物理布局/通信/归约；PP 层间/微批/传 KV；远程/CPU/存储分层需地址/传输/延迟/一致/引用/失效/安全；块大小/映射/共享/复制/恢复/故障；调度/routing/迁移。

**Q8：KV 量化/压缩/offload 与块管理怎样配合？**
回答要点：块内 dtype/scale/块大小/布局/压缩/量化元数据/精度；offload CPU/NVMe/远端需块表/地址/传输/预取/逐出/失效/一致性/带宽；质量/精度/延迟/容量/内核支持；块管理要跨设备/分层/回收/监控。

**Q9：Block Manager 的指标/调试/正确性怎样保证？**
回答要点：块总数/空闲/已用/共享/COW/碎片/分配失败/回收/泄漏/换出/重算/等待；块表/seed/请求映射日志/trace；单测分配/释放/共享/COW/并发/取消/异常/OOM；对比参考实现/输出/内存不重复释放/不越界。

**Q10：PagedAttention 的 Block Manager 与 vLLM 工程实现有哪些常见坑？**
回答要点：块表/逻辑到物理映射/共享/COW/refcount 泄漏/重复释放/竞态/线程安全；前缀 hash/版本/权限/失效；block size/碎片/调度失败/抢占/OOM/释放/调度锁/CPU copy/kernel 兼容；升级/测试/观测/参数默认/负载。
