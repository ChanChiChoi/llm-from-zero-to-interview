# 第 44 章：nano-vLLM 学习路线

前面已经讲过请求生成、KV Cache、调度、vLLM、SGLang 和 PD 分离。现在要把这些概念放回代码里。本章用 nano-vLLM 做一次“从请求入口一路读到 GPU 执行”的源码练习。

读源码时先想象一条具体请求：用户给出 prompt，程序把它变成 token，engine 为它保存状态，scheduler 决定何时执行，KV manager 找到可用空间，model runner 调用模型，sampler 选出下一个 token，再把 token 放回请求中。看懂这条路径，比背住几十个类名更重要。

[nano-vLLM 官方仓库](https://github.com/GeeeekExplorer/nano-vllm)把项目定位为轻量的 vLLM 实现，并在 README 中列出 prefix caching、tensor parallelism、编译和 CUDA graph 等功能。项目适合学习核心骨架；它的 README、main 分支和功能都可能变化。**先固定代码版本，再开始读。**

## 44.0 本讲范围与资料

本章讲如何用 nano-vLLM 学习推理服务的代码组织和请求生命周期，重点看 LLM API、engine、sequence、scheduler、block manager、model runner、attention 和 sampler。

本章不把 nano-vLLM 当生产服务来部署，也不把某个 commit 的函数名或性能结果说成固定事实。GitHub 仓库当前没有正式 release，因此建议先记录自己读的 commit 和运行环境：

```bash
git rev-parse HEAD
```

目录和接口以后可能改变，但“请求怎样进入队列、KV 怎样分配、哪一轮执行什么、结束后怎样释放”仍然是源码阅读的主线。来源和版本边界见本章末尾的研究记录。

## 44.1 本章目标

读完后，你应该能做到：

1. 说清 nano-vLLM 适合学习什么，以及它不能代表什么。
2. 从一次 `generate()` 调用追踪到 engine step 和 token 返回。
3. 解释 `Sequence`、`Scheduler`、`BlockManager`、`ModelRunner` 各自负责的事情。
4. 说明 KV block 如何分配、追加、复用和释放。
5. 看懂一轮 Prefill 或 Decode 前后，请求状态发生了什么变化。
6. 设计一次可复现的小实验，说明调度或 KV 改动改变了哪些指标。
7. 用项目中的代码证据回答推理框架面试问题。

## 44.2 先明确学习目标

读教学项目最容易走偏的方式，是从第一行开始逐行阅读，看到模型层、CUDA kernel 或辅助函数就停下来钻细节，最后仍然说不清一次请求怎么完成。

更有效的目标是：选一个入口调用，追踪它经过的对象和队列，再用代码确认这些对象的状态在哪儿改变。每读一个模块，都回答三个问题：

1. 它接收什么输入？
2. 它改变什么状态或资源？
3. 它把什么结果交给下一个模块？

教学项目也不一定覆盖生产系统需要的鉴权、租户配额、服务发现、故障恢复、完整 streaming、跨节点调度和运维体系。阅读时要把“我从这里学到了核心机制”与“生产系统已经有完整能力”分开。

## 44.3 推荐先看项目结构

先从 [官方仓库目录](https://github.com/GeeeekExplorer/nano-vllm/tree/main/nanovllm/engine) 和 README 看起。当前仓库可以看到 engine 目录中的 `llm_engine.py`、`scheduler.py`、`sequence.py`、`block_manager.py`、`model_runner.py` 等文件。实际文件和职责以你固定的 commit 为准。

可以用下面这张表建立第一轮地图：

| 模块 | 先用一句话理解 | 打开文件后重点找什么 |
| --- | --- | --- |
| `example.py` / `llm.py` | 用户如何提交一批 prompt | 参数如何被整理，结果如何返回 |
| `sampling_params.py` | 每个请求的生成设置 | 哪些参数被 engine 和 sampler 使用 |
| `llm_engine.py` | 请求如何进入循环并逐步完成 | 添加请求、调用 step、收集结果的顺序 |
| `sequence.py` | 一个请求的运行记录 | token、长度、结束原因和 KV 映射如何变化 |
| `scheduler.py` | 哪些序列进入本轮执行 | waiting/running 队列、容量限制和抢占条件 |
| `block_manager.py` | KV block 怎样分配和回收 | free block、block table、复用和释放 |
| `model_runner.py` | 一批请求如何变成模型输入 | token、position、KV 映射和采样的衔接 |
| `layers/attention.py` | 模型如何读写 KV | Prefill/Decode 的 KV 访问路径 |
| `layers/sampler.py` | logits 如何变成 token | 请求参数如何影响采样 |
| `models/` | 具体模型如何执行 forward | model runner 传入的数据怎样被消费 |

目录名给你线索，真正的职责要沿调用关系确认。不要因为模块叫 `scheduler` 就假设它实现了生产级的公平调度。

## 44.4 推荐阅读顺序

按照一次请求的生命周期读，先从用户能看到的路径开始：

1. `example.py`：观察调用者传入什么。
2. `llm.py`：看 `generate()` 如何接收输入并调用 engine。
3. `sampling_params.py`：看生成配置怎样传递。
4. `sequence.py`：看请求状态怎样被保存和更新。
5. `llm_engine.py`：看请求循环、step 和结果收集。
6. `scheduler.py`：看 waiting/running 请求怎样组成一轮工作。
7. `block_manager.py`：看 KV 空间怎样分配和释放。
8. `model_runner.py`：看高层请求怎样变成模型计算所需的 tensor。
9. `attention.py` 和 `sampler.py`：看 KV 访问和 token 采样。
10. 最后看模型文件、并行和编译优化。

边读边记三个东西：文件/函数名、输入输出、你观察到的状态变化。项目更新后函数名可能变化，但这张“调用关系 + 状态变化”地图仍然有用。

## 44.5 第一遍：只追踪一次 generate

第一遍只追踪一次最简单的 `generate()` 调用。仓库的 [官方示例](https://github.com/GeeeekExplorer/nano-vllm/blob/main/example.py)可以作为入口：先看用户构造 `LLM`、`SamplingParams` 和 prompt，再看调用后拿到什么结果。

在你固定的 commit 里，把路径画成类似这样：

```text
example
  -> LLM.generate
  -> tokenizer / prompt 处理
  -> 创建 Sequence
  -> Engine 接收请求
  -> Scheduler 选出本轮序列
  -> ModelRunner 准备输入并执行
  -> Sampler 选 token
  -> Sequence 更新状态
  -> 结束时整理输出并释放资源
```

图里的某些步骤可能在一个函数中完成，也可能顺序略有不同，必须按你 checkout 的源码核实。第一遍先不追 CUDA graph、Attention kernel 和所有并行细节。先回答：**一个 prompt 怎样变成一个持续前进、最后结束的 Sequence？**

建议记录一张“对象接力表”：

| 时点 | 当前对象 | 主要持有什么 | 交给谁 |
| --- | --- | --- | --- |
| 用户调用 | prompt 和采样参数 | 原始输入 | LLM wrapper |
| engine 接收 | Sequence/request | token、配置、状态 | Scheduler |
| 组成一轮工作 | batch/序列列表 | 本轮执行对象 | ModelRunner |
| 执行后 | logits/token 与更新后状态 | 新 token、KV 进度 | Engine/Scheduler |
| 请求结束 | 输出文本和完成原因 | 最终结果 | 调用方 |

面试官问“请求从 API 到 GPU 经历什么”时，你可以沿这张表讲，不需要从模型架构开始背。

## 44.6 第二遍：读 Sequence

Sequence 是请求在生成期间的“运行记录”。它不只是 prompt 的 tensor，因为请求会经历多轮执行，每轮都要记住此前生成了什么、还有没有空间以及什么时候结束。

阅读 `sequence.py` 时，分别找这些信息：

- 输入 token 和已生成 token 如何保存；
- 当前长度和下一个 position 怎样得到；
- 是否有结束标记、最大生成长度或其他完成原因；
- KV block table 或类似映射存在哪里；
- append token、标记完成和清理由谁调用。

画一个简单的状态变化：

```text
收到 prompt
  -> 等待调度
  -> 执行 Prefill
  -> 追加第一个输出 token
  -> 多轮 Decode，每轮继续追加 token
  -> 命中结束条件
  -> 释放请求资源
```

有些实现会在 Prefill 阶段采样出首 token，有些把首 token 的采样放到后续 Decode 路径；不要凭概念猜，沿当前调用顺序确认。

## 44.7 第三遍：读 Scheduler

Scheduler 决定这一轮让哪些请求进入模型执行。它可能维护等待中的新请求和已经有 KV、继续生成的请求，并按容量规则组成一批工作。

读源码时，先找到：

1. 请求如何加入等待队列。
2. 一轮 `schedule` 返回什么。
3. 新请求和正在生成的请求分别如何处理。
4. 队列满、KV 空间不足或请求太长时发生什么。
5. 执行结果回来后，队列和 Sequence 怎样更新。

不同教学版本可能采用不同优先级、抢占方式和 batch 限制。要以固定 commit 的代码为准。关注调度策略的工程结果：

| 调度选择 | 可能改善 | 可能变差 |
| --- | --- | --- |
| 多接收新 Prefill 请求 | 新请求更早开始 | 正在生成的请求可能等更久 |
| 优先推进 Decode | 输出过程更稳定 | 新请求可能排队更久 |
| 凑更大 batch | GPU 工作更集中 | 单轮执行时间和排队可能变长 |
| 限制每轮 token 数 | 降低单轮长任务的影响 | 长 prompt 可能需要更多轮完成 |

所以 Scheduler 不只是“凑一个 batch”。它在处理请求顺序、显存容量和延迟目标之间的取舍。读完后，最好能用一条具体请求解释它为什么进入或没有进入当前批次。

## 44.8 第四遍：读 Block Manager

Block Manager 管理请求使用的 KV 空间。你可以先把它想成仓库：每个请求需要存下已经处理过 token 的 K/V，manager 把可用空间切成固定大小的小块，再记录每个 Sequence 使用哪些块。

要区分三个东西：

- **逻辑 token 位置**：请求上下文中的第几个 token；
- **物理 KV block**：GPU 内存里实际存放数据的一块空间；
- **block table**：把逻辑位置映射到物理 block 的表。

阅读 `block_manager.py` 时，查这些路径：

1. 空闲 block 如何表示和领取？
2. 新请求 Prefill 前需要多少空间，怎样检查容量？
3. Decode 生成更多 token 时，什么时候需要追加 block？
4. 请求结束或被抢占时，block 怎样释放？
5. Prefix Cache 命中时，block 是复用还是复制？释放请求后谁仍然拥有它？

不要只看“分配”函数，还要从 scheduler 找调用位置，再看请求结束时如何回收。能把“Sequence 记录逻辑位置、Block Manager 管理物理空间、Attention 按映射读写 KV”讲清楚，就是理解 Paged KV 管理的好起点。

## 44.9 第五遍：读 Model Runner

Model Runner 把 scheduler 选出的高层请求整理成模型能处理的输入，再收集模型输出。你可以从“Sequence 列表如何变成一批 tensor”来读：

```text
Sequence list
  -> token IDs 与 position
  -> KV block 映射或 slot 信息
  -> model forward
  -> logits
  -> sampled token IDs
```

分别追 Prefill 和 Decode：Prefill 通常要处理 prompt 中尚未计算的许多 token；Decode 每轮主要推进正在生成的序列。具体 batch 格式和准备代码以仓库版本为准。

读的时候检查：position、block table、KV 写入位置、batch 顺序和输出 token 怎样重新对应到原来的 Sequence。若模型运行后返回的是一个 token 列表，还要找到 engine 如何把每个 token 分配回对应请求。

## 44.10 第六遍：读 Attention

Attention 是模型计算与 KV Cache 的交界处。读这部分时，不用先推导注意力公式，先沿代码查数据：

1. 本轮的 Q、K、V 从哪里生成？
2. 当前 K/V 怎样写入 KV Cache？
3. 历史 K/V 怎样按 block table 找到？
4. Prefill 和 Decode 是否采用不同输入或 kernel 路径？
5. Attention 计算结果如何返回模型后续层？

可以把职责理解成：Model Runner 告诉 Attention“本批有哪些 token、位置和 KV 映射”，Attention 使用这些信息完成读写和计算。由此能看到为什么 KV Cache 不只是一个普通 tensor：它还要与 block 分配、Sequence 状态和 GPU kernel 的读写约定一致。

## 44.11 第七遍：读 Sampler

模型 forward 给出 logits，Sampler 根据请求参数选出下一个 token。它把“模型觉得哪些 token 分数高”变成“本次请求实际输出哪个 token”。

读源码时查：

- greedy 与随机采样如何区分；
- temperature、top-k 或 top-p 是否在当前版本实现；
- 参数是全批次共用，还是每个请求单独使用；
- 采样结果怎样写回 Sequence；
- stop token、最大长度和停止条件由 sampler 还是 engine 处理。

不要因为 README 提到某项优化，就假设当前 sampler 已覆盖所有生产参数。以你固定的代码和实际接口为准。做改造时，Sampler 是合适的扩展点之一，但还要测试不同请求的参数是否互相串用。

## 44.12 第八遍：读模型结构

最后再看模型文件，例如仓库中的具体 model implementation。到这一步，问题不是“Transformer 每一层是什么”，而是：**Model Runner 准备好的 token、position 和 KV 信息如何进入模型 forward？**

顺着 embedding、decoder layer、attention、MLP、norm 和输出头读一遍，然后确认：

- Prefill 与 Decode 的输入长度有什么不同？
- position 怎样与已有上下文对齐？
- KV Cache 在模型层怎样被写入和读回？
- tensor parallel 改变了哪些权重或计算路径？

把 serving 视角带进模型代码，能避免把源码阅读变成单独复习 Transformer。

## 44.13 把 nano-vLLM 映射回本书前面章节

用下面的表把章节概念与代码位置连起来。文件路径以固定 commit 为准：

| 本书主题 | 在 nano-vLLM 中找什么 |
| --- | --- |
| 最小 generate loop | `LLM.generate()` 与 engine 主循环 |
| Sampling | `sampling_params.py`、sampler |
| KV Cache | attention 的 KV 读写与 block 分配 |
| Batched Prefill | Model Runner 的 prompt 输入准备 |
| Batched Decode | running Sequence 如何进入下一轮执行 |
| Scheduler | waiting/running 队列和准入逻辑 |
| Paged KV / Block Manager | block table、物理空间领取与释放 |
| Continuous Batching | engine step 如何组合不同进度的请求 |
| Prefix Cache | 前缀识别、KV block 复用和回收 |
| Tensor Parallel | 权重 shard、rank 通信和模型执行 |
| PD 分离 | 可观察的阶段边界，以及当前教学项目没有覆盖的生产交接问题 |

这张表提供找源码的路线。具体功能是否完整、是否修改过实现，仍要在自己 pin 的版本里核对。

## 44.14 一轮 Engine Step 应该怎么理解

把前面读到的函数连起来，可以把一轮 Engine Step 讲成这样：

```text
1. Scheduler 检查等待中的新请求和正在生成的请求。
2. 根据当前代码里的优先级和容量规则选出本轮工作。
3. 为需要执行的请求确认或追加 KV 空间。
4. Model Runner 准备 token、position 和 KV 映射。
5. 模型执行并产出 logits。
6. Sampler 为相应请求选出 token。
7. Engine 把 token 和执行状态写回 Sequence。
8. 已结束请求触发资源回收；未结束请求等待下一轮。
```

注意，这只是理解用的主线图；函数的实际调用顺序、是否在同一批混合 Prefill/Decode、何时采样首 token，都要在源码里验证。

Continuous batching 的直观含义是：系统在一轮一轮推进活动请求时，可以按调度情况让新请求加入或让已完成请求离开，不必等一大批请求全部结束再整体返回。要判断一个教学项目怎样实现它，应看队列更新和每轮 batch 的实际代码，而不是只看项目介绍里的名词。

## 44.15 读 Prefix Cache 时看什么

如果你固定的 nano-vLLM 版本实现了 Prefix Cache，再追它的查找和所有权。不要只看“命中率”。要回答：

1. 哪些 token 会参与前缀匹配或哈希？
2. 命中后复用的是哪些 KV block？
3. 新请求的未命中后缀怎样继续 Prefill？
4. Sequence 结束时，哪些 block 可以释放，哪些仍被缓存持有？
5. 空间不足时如何淘汰？
6. 不同模型、模板或租户的缓存如何避免错误混用？

这里最容易忽略的是“谁拥有这个 block”。如果 Sequence 结束就无条件释放，仍被其他请求或缓存引用的 block 可能出错；如果一直不释放，显存会被占满。

## 44.16 读 Tensor Parallel 时看什么

README 将 Tensor Parallel 列为 nano-vLLM 的功能。入门时先看切分与执行路径，不用一开始深入每个通信 kernel：

1. 哪些权重按 rank 切分，哪些会复制？
2. 哪个进程或 rank 负责接收 batch？
3. 其他 rank 如何收到本轮输入？
4. 哪些层执行后需要跨 rank 通信或聚合？
5. 输出结果由哪个 rank 返回？

把看到的代码画成“数据发往哪些 rank、何处同步、结果如何回来”的图，再与单卡路径比较。TP 能把模型计算分到多个设备，也会增加通信和同步；是否适合某个部署，需要按模型规模、硬件拓扑和请求长度实测。

## 44.17 nano-vLLM 和生产级 vLLM 的差距

README 把 nano-vLLM 描述为轻量实现，并介绍 offline inference 和若干优化功能。小而集中的代码让它适合学习；具体某项功能存在，也不代表它覆盖了生产中所有故障、隔离、运维和兼容要求。[官方 README](https://github.com/GeeeekExplorer/nano-vllm/blob/main/README.md)。

把它与生产框架比较时，不要只问“有没有某个模块”。按你的部署要求逐项查：

- 是否有稳定的 HTTP/OpenAI 兼容接口和异步流式语义；
- 是否支持你的模型、硬件、量化、LoRA 和并行方式；
- 是否有多租户、鉴权、限流和资源配额；
- 是否提供充分的 metrics、logs、traces 和健康检查；
- worker 崩溃、取消、重试、发布升级和回滚怎样处理；
- 长时间运行时显存、缓存、队列和连接如何治理。

如果你准备长期学习或复现实验，先固定 commit 并记录模型、依赖、GPU 和请求样本。当前仓库没有正式 GitHub release，直接跟随 `main` 会让两次阅读看到不同代码；用代码仓库的当前状态做技术结论时，也要标明版本和适用范围。[Releases 页面](https://github.com/GeeeekExplorer/nano-vllm/releases)。

## 44.18 适合做的改造练习

做练习时，先建立基线：固定模型、输入输出长度分布、并发和硬件，记录 TTFT、TPOT/inter-token latency、吞吐、KV 使用和失败率。再一次只改一个策略，便于看出因果。

**练习一：增加请求时间线。** 记录请求进入、入队、Prefill 开始/结束、首 token、后续 token 和结束时间。看延迟主要花在哪一段。

**练习二：记录 Scheduler 决策。** 每轮打印等待数、运行数、本轮选中的序列、受限原因和可用 KV block。用小流量先读懂行为，避免只看到最后的吞吐数字。

**练习三：比较调度取舍。** 对比当前策略与一种简单优先级变化，观察新请求等待和已运行请求 token 间隔的变化。确保两组使用同一份请求样本。

**练习四：做 token budget 或 chunked Prefill。** 先定义要改善的指标，再记录长输入被拆分后 Prefill 等待和 Decode 间隔怎样变化。

**练习五：做 KV block 可视化。** 展示请求申请、追加、释放和缓存保留过程。确保结束、超时和取消都能进入释放路径。

**练习六：检查 Prefix Cache 生命周期。** 对重复前缀和不同前缀分别运行，观察命中后计算量、KV 占用和淘汰行为。

**练习七：扩展 sampler。** 选一个当前版本尚未覆盖的参数，实现后确认不同请求的参数不会串用，并检查结束条件。

**练习八：包一个最小 HTTP 服务。** 明确 offline `generate()` 与 online serving 的差异：并发、流式响应、取消、超时、鉴权、错误码和资源隔离都需要单独设计。

每项练习都应保留改动前后的测量条件和结果。不要因为一次短跑结果就写“性能提升”，也不要把教学实现的原型当成生产上线方案。

## 44.19 适合写进简历的项目描述

简历要写你实际做过什么、怎样验证，不能只写“阅读了 nano-vLLM”。可以按这个句式组织：

```text
基于固定 commit 的 nano-vLLM 学习并改造了 [具体模块]，实现 [实际功能]；通过 [固定模型、硬件和请求样本] 比较改动前后 [具体指标]，记录到 [实际结果]，并分析了 [观察到的取舍或限制]。
```

例如，只有你确实做过相应改动和测量时，才可以写：

```text
基于 nano-vLLM 改造 Scheduler，增加请求阶段时间线和 KV block 使用统计；在固定模型、GPU、输入输出长度和并发下，对比两种 Prefill 调度策略的 TTFT、TPOT p95/p99 与 KV 占用，并记录长输入请求对 Decode 间隔的影响。
```

项目说明要能回答：读了哪些文件、改动如何工作、实验怎样控制变量、结果有哪些适用边界。不要把 README 的性能数字写成自己的测量结果。

## 44.20 面试官会怎么问

### 44.20.1 问：nano-vLLM 适合用来学习什么？

讲它适合沿小型代码理解请求入口、engine loop、Sequence、Scheduler、KV block manager、Model Runner、Attention 和 Sampler；同时说明它是学习框架，不足以证明生产部署能力。

### 44.20.2 问：你按什么顺序读？

从 `example` 和 `LLM.generate()` 开始，追 Sequence 的状态，然后看 engine step、scheduler、KV block 生命周期、model runner，最后看 Attention、Sampler 和模型结构。这个顺序跟请求真实流向一致。

### 44.20.3 问：Block Manager 解决什么问题？

它负责把请求的逻辑 token 位置映射到实际 KV 空间，管理 block 的分配、追加、复用和释放。Sequence 保存请求进度，Attention 按映射读写，Scheduler 还要考虑可用容量。

### 44.20.4 问：怎样确认一个调度策略有改善？

固定模型、硬件、流量和资源预算，重复对照不同策略；看端到端延迟分位数、吞吐、失败和 KV 使用，并按请求长度分组。还要解释哪个请求群体变好、哪个可能变差。

### 44.20.5 问：nano-vLLM 和生产服务有什么差别？

从部署要求逐项核实 API、并发和流式语义、租户隔离、观测、失败恢复、硬件兼容和发布回滚。不要因为代码里有 Scheduler 或 Prefix Cache 就推断这些能力已满足生产要求。

## 44.21 标准回答模板

面试官问“你如何通过 nano-vLLM 学习 vLLM-like engine”，可以这样组织：

```text
我先固定 nano-vLLM 的 commit 和运行环境，然后沿一次 generate 调用追踪请求生命周期。先看 example 和 LLM.generate 怎样创建请求，再看 Sequence 保存哪些状态，接着看 engine loop 和 Scheduler 如何决定本轮执行，之后看 Block Manager 如何分配和释放 KV，再追 Model Runner、Attention 和 Sampler 如何把序列变成模型输入并返回 token。

我会重点画出每轮执行前后各对象发生的变化，而不是只记文件名。若要验证调度改动，我会固定模型、GPU 和请求分布，记录 TTFT、TPOT、请求等待、KV 占用和错误率，并分析不同长度请求之间的取舍。

nano-vLLM 适合理解小型 serving engine 的主干。生产服务还需要根据部署要求核实接口、租户、观测、硬件兼容和故障恢复；我不会把教学项目的接口或 README benchmark 当作生产保证。
```

## 44.22 小练习

1. 固定一个 nano-vLLM commit，记录 commit、模型、依赖和硬件信息。
2. 从 `example.py` 画出一次 `generate()` 的调用路径。
3. 标出 Sequence 中请求输入、生成进度、结束状态和 KV 映射分别在哪里更新。
4. 画出 Scheduler 如何选择本轮请求，以及空间不足时采取的动作。
5. 追踪一个请求的 KV block 从申请、追加到释放的完整路径。
6. 说明 Model Runner 如何把 Sequence 转成模型输入，又如何把 token 对应回请求。
7. 选择一项调度改动，写出对照条件、观测指标和停止条件。
8. 解释 Prefix Cache 命中后 Sequence 结束时，为什么不能总是立刻释放所有相关 block。
9. 用自己的话说明教学项目与生产 serving runtime 的差别。
10. 写一段能在面试中复述的源码阅读路线，并说明你实际验证了什么。

## 44.23 本章总结

nano-vLLM 适合用较小代码学习推理框架的主要部件。学习时固定版本，从一次 `generate()` 调用出发，沿请求状态、调度、KV 管理、模型执行和采样往下追。

真正理解的标志，是你能解释一次 Engine Step 中哪些请求进入了本轮、KV 如何映射到物理 block、Model Runner 执行后 token 怎样回到 Sequence，以及请求结束时资源怎样释放。

把概念变成工程能力，还要做有对照的测量，说明改动影响了哪些请求和指标，并说清结果边界。下一章会继续用 `tiny-llm` 学习另一类教学项目，并对照本章的源码路线。

## 44.24 研究证据记录

来源、项目版本和结论边界见[研究记录](../../research/book-24-llm-inference-engine/book24-nanovllm-learning-route-evidence-2026-12-09.md)。

## 本章面试题

**Q1：nano-vLLM 适合用来学习什么？**
回答要点：小型 vLLM 思路的教学实现：请求/调度/批/KV/块管理/PagedAttention/continuous batching/worker/engine/采样/generate/stream(可能)；用于对照本册 16-25 章机制/读源码/画请求与 KV 流；非生产/完整特性，具体支持看版本/README/源码。

**Q2：读 nano-vLLM 前应准备哪些概念/环境？**
回答要点：Transformer/KV/attention/位置/mask/采样；prefill/decode/批/连续批/块/页表/前缀/调度/队列/worker/engine；PyTorch/CUDA/GPU 环境/依赖/模型权重/tokenizer；本册章节先读；准备最小模型/测试/日志/调试，不直接从模型 kernel 细节开始。

**Q3：推荐按什么顺序读 nano-vLLM？**
回答要点：README/结构→入口/配置/模型加载→请求/队列/调度→KV/块/块表/内存→model runner/forward/prefill/decode→采样/停止/流式/指标→完成/释放/错误/取消→对照 vLLM 生产差；每步画数据流/状态/资源并跑小实验验证。

**Q4：nano-vLLM 的 Block Manager/KV 管理读什么？**
回答要点：块池/块大小/块表/空闲块/分配/释放/引用/前缀/COW（如有）/请求块序列/槽位/位置/变长/尾部；KV tensor 形状/层/头/维/精度/设备/布局/读写；调度/预分配/容量/OOM/碎片；用人工小例追踪块分配/回收/请求映射。

**Q5：nano-vLLM 的 Scheduler/连续批读什么？**
回答要点：等待/运行/完成队列、每步选请求/批/token/KV/块/预算/长度/停止、prefill/decode 混合/抢占（如有）、完成移除/新入、释放/错误；与 worker/块管理/采样/流式交互；对照 continuous batching/vLLM 调度/公平/优先级/抢占/版本差异。

**Q6：nano-vLLM 的 Engine/Worker/模型执行路径怎样走？**
回答要点：入口/初始化模型/KV/块池→生成/调度循环→worker/model forward/KV/位置/mask/注意力/采样→停止/输出→释放/统计；单 GPU/多 GPU?/同步/异步?/批? 具体看实现；找关键类/函数/状态/数据/错误/指标/扩展点。

**Q7：nano-vLLM 与生产 vLLM 差什么？**
回答要点：规模/性能/内核/CUDA graph/量化/FlashAttention/全部模型/并行 TP/PP/EP/多机/PD/前缀/抢占/多租户/鉴权/限流/协议/流式错误/重试/观测/部署/安全/兼容/测试/维护；教学简化不是生产缺陷，但需明确不能直接上线/外推性能/安全/功能。

**Q8：怎样确认你读懂了 nano-vLLM 的调度/KV 改动？**
回答要点：画请求/块/批/状态图；写小测试/改一个参数（批/块/调度/前缀）观察 KV/显存/调度/输出/指标；对照参考/profiler/打印；找 bug/边界/失败；说明收益/代价/正确性；能复述源码路径/版本/环境/自己改动，不只背概念。

**Q9：nano-vLLM 的源码学习常见坑/误区？**
回答要点：只读不跑/版本过期/依赖/显存不足/模型不匹配；把简化实现当 vLLM 全貌/性能；忽略 KV/块/位置/缓存/释放/取消/异常；看不懂就跳 kernel/嵌套；无测试/日志/指标；混淆 prefill/decode/批/调度/层；不看 README/配置/版本/许可证。

**Q10：面试中怎样用 nano-vLLM 讲推理框架？**
回答要点：说明项目/版本/自己读/改的部分；从一次请求/调度/KV/批/释放讲机制，结合生产差异/取舍/失败/指标；诚实区分教学/生产/自己实现/未验证；被追问给源码路径/数据/实验/边界，不夸大项目经验。
