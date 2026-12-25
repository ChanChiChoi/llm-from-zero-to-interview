# 第 53 章：构建 serving engine 的 benchmark、指标和调参实验框架

假设你把 scheduler 的一个参数调大后，benchmark 显示 output tokens/s 上升了。这个结果听起来不错，但线上用户可能同时遇到首 token 等得更久、流式输出停顿更多，或者一部分长请求反复抢占。

因此，serving benchmark 不是跑一次脚本、抄下一个数字。它要回答三个实际问题：

1. 这次实验到底模拟了什么请求和到达方式？
2. 指标从哪个时间点开始、在哪个时间点结束，统计了哪些请求？
3. candidate 的变化是否由这次调参造成，是否值得用在目标业务？

本章按一个工程闭环展开：固定 workload 和配置，发出请求并记录 trace，算出指标，再和 baseline 对比，最后根据证据决定下一轮实验。全章不引用未经本地验证的性能数字。

## 53.0 本讲范围与资料

一台 serving engine 可以从不同层次做 benchmark：

| 测量层次 | 主要覆盖 | 适合回答的问题 |
| --- | --- | --- |
| kernel 或 model runner | 固定 batch 下的模型计算 | 某个算子或模型执行路径是否变快 |
| engine 内部 | scheduler、KV 管理和模型执行 | 单轮计划与状态更新是否有效率 |
| 在线 serving 接口 | 客户端、协议、排队、服务端和输出 | 用户请求在真实调用链路中的体验如何 |

这些层次的结果不能直接当成同一个指标。比如，一次 model runner 测量通常不包含 HTTP、网关排队或客户端处理；在线请求则可能把这些时间一起算进去。当前 vLLM 文档将 forward、feature/regression 和在线 serving benchmark 分开说明；SGLang 也分别提供在线 serving、单 batch server、离线 engine 和 model-runner benchmark。[vLLM Benchmark CLI](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)；[SGLang Bench Serving Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)

本章主要讨论 serving engine 的在线与 engine 内部观测。重点是测量边界、负载设计、请求和 step trace、参数比较及报告；不规定某个框架的 CLI、硬件、模型版本或生产容量。

## 53.1 本章目标

读完本章后，你应该能：

- 解释 TTFT、TPOT、ITL、E2E latency 和 throughput 的测量起止点。
- 说明为什么指标名字相同，仍可能因为采样粒度、分母和客户端计时点不同而不可直接比较。
- 设计短请求、长 prompt、共享 prefix、长短混合和 KV 压力等不同目的的 workload。
- 区分并发压力和固定到达率压力，并发现压测客户端自身的排队。
- 把请求级结果和每轮 engine step 的队列、调度及 KV 状态关联起来。
- 固定实验条件、保留失败请求并进行参数对比，最终说清优化收益和代价。

## 53.2 为什么 benchmark 是 serving engine 的核心模块

改一个 scheduler 参数可能同时改变多个结果。更大的 batch 可能让 GPU 一次处理更多工作，也可能让新请求等更久；启用 prefix cache 可能减少重复计算，也可能让缓存 blocks 占住资源；提高准入并发可能提升吞吐，也可能增加 preemption 和尾延迟。

如果只看一个数字，就很容易把局部变化当成整体改进：

| 观察到的现象 | 还需要继续检查 |
| --- | --- |
| output tokens/s 增长 | TTFT、TPOT、失败率和排队是否变差 |
| prefix hit ratio 增长 | 实际少算了多少输入 token，缓存是否挤压活动 KV |
| GPU 利用率增长 | 用户延迟、成功请求速率和稳定性是否符合目标 |
| OOM 减少 | 是否改成了长时间排队、拒绝或大量抢占 |

先把业务目标说清楚，再决定优化方向。交互式聊天、离线批处理和在线 API 对延迟、吞吐及拒绝率的要求并不一样。

## 53.3 四个最基础的用户侧指标

每个指标都要说明**客户端在哪里计时、开始和结束事件是什么、统计单位是什么**。vLLM 文档也提醒不同 benchmark 工具的术语并未完全标准化；比较时应核对测量点和定义，而不是只看名字。[vLLM latency metrics](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)

### 53.3.1 TTFT

TTFT 是 time to first token。在线 benchmark 通常从请求计划发送或实际发送开始，计到客户端收到第一个非空生成内容为止。

客户端测得的 TTFT 可能包括客户端排队、网络、网关、服务端排队、tokenization、prefill、采样和首个响应传输。它回答的是“调用方等了多久才看到第一段生成内容”，并不等于纯模型 prefill 时间。

要进一步定位，最好同时保留服务端收到请求、入队、首次调度和首 token 发出的时间。这样才能判断时间主要花在压测客户端、网络、排队还是模型执行。

### 53.3.2 TPOT

TPOT 是 time per output token。常见口径是对每个请求计算“从首 token 之后到请求结束的生成时间”，再按后续输出 token 数平均。也就是说，它描述的是一条请求生成阶段的平均 token 间隔，不包含首 token 之前的等待。

比较时还要查一个细节：如果请求只生成一个 token，后续 token 数为零，该工具如何报告 TPOT？有的工具会记作 0，有的会标为空或不纳入统计。不能自行把缺失值当成零。

### 53.3.3 E2E latency

E2E latency 是 end-to-end latency，常见边界是客户端提交请求到收到最终响应。它包括等待首 token 的时间和后续生成时间，具体是否包含客户端限流等待、网络传输、结束标记或空响应，要看 benchmark 工具。

请求被取消、超时或失败时，也要记录其结果。只对成功请求计算 latency，可能会让拒绝大量慢请求的配置看起来更快。

E2E latency 应明确从客户端发起、服务端接收、排队、首 token、完整输出还是流结束，并区分是否含网络/工具/多轮；报告 p50/p95/p99 与输入输出长度/并发/模型/缓存切片，避免用平均掩盖尾延迟。若只测服务端内部耗时会漏掉网关/排队/连接和客户端问题。

### 53.3.4 Throughput

Throughput 至少要分清下面几类：

- **request/s**：测量窗口里完成了多少请求，除以窗口时长。
- **input tokens/s**：窗口里处理的输入 token 数，除以窗口时长。
- **output tokens/s**：窗口里生成的输出 token 数，除以窗口时长。
- **total tokens/s**：按工具定义，把输入与输出 token 合计后除以窗口时长。

分母通常是整个 benchmark 测量窗口，不是把每个请求各自的延迟相加。报告还应说明是统计全部完成请求，还是只统计成功请求。若服务有明确的 TTFT、TPOT 或 E2E 目标，可以另报满足所有目标的 request goodput；它回答“每秒有多少请求既成功又在服务目标内完成”。

不同工具对 output token throughput 的定义也可能有细节差异。例如是否把首 token 算入吞吐、输入中多模态 token 如何计数，都要检查工具文档。[NVIDIA GenAI-Perf metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html)；[SGLang goodput and metrics](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)

## 53.4 平均值为什么危险

看一个很小的例子：99 个请求各用 1 秒完成，另一个请求用了 60 秒。平均延迟只有 1.59 秒，但最慢的用户等了一分钟。这个均值把一个严重的尾部问题藏起来了。

所以常见报告会同时提供 p50、p90、p95 或 p99。p50 描述中间请求，p99 用来观察慢请求尾部，但它需要足够多的样本。只有一百个请求时，p99 已经非常接近最慢的那一个；一次运行得出的 p99 不一定稳定。

记录请求数、测量时长和重复轮次。不要把某一轮的尾分位数当成精确常数；若样本很少，应说明这个结果只能用于初步观察。MLPerf 规则按不同场景规定尾延迟观察方式，并讨论了样本数量对分位数估计的影响。[MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

## 53.5 engine 内部指标

用户侧指标告诉你“结果如何”，内部指标和 trace 帮助回答“为什么”。先选一组能关联到请求和 engine step 的指标，不要一开始就堆出几十个没有解释的名字。

### 53.5.1 scheduler 指标

重点记录：

- waiting、running 和被暂停请求的数量及排队时长。
- 每轮 scheduler 用时、选中的请求数和计划 token 数。
- prefill 与 decode 输入各自的 token 数、chunk 大小和延迟。
- admission、延迟准入、拒绝和抢占的数量及原因。

队列长度是瞬时 gauge，排队时长是请求级观测，两者不能互相替代。队列人数稳定但其中某类请求一直排不到，也可能发生饥饿。

### 53.5.2 KV cache 指标

至少观测 KV 总容量、活动请求占用、可分配空间、缓存保留块、分配失败、回收或 eviction，以及抢占触发情况。

各运行时可能把 cached、active、free 统计成不同口径。有些是互斥分类，有些描述引用状态，不能不看定义就把几个 gauge 相加。还要记录高水位和时间变化；压测结束时的 free blocks 可能看不出中途曾经耗尽。

KV 指标至少包括容量/已用/空闲块、碎片、共享/COW、前缀命中、驱逐/换出、请求上下文与输出长度、KV 等待/分配失败和显存水位；按模型/负载/并发/请求切片，并关联 TTFT/TPOT/吞吐。只看 KV 使用率无法判断是容量不足、碎片、缓存占用还是调度/批不合理。

### 53.5.3 prefix cache 指标

一起看 lookup 请求数、命中请求数、命中 token 或 block 数、实际少执行的 prefill token 数、淘汰量和活动引用。先定义 hit ratio 的分母：它可以是 lookup 次数、请求数或待处理的前缀长度，三个比例含义不同。

命中增加不自动代表延迟下降。要把缓存命中和请求的 prefill 工作、TTFT、block 占用及 eviction 联系起来，并分别测 cold cache 与 warm cache。

### 53.5.4 preemption 指标

记录抢占请求数、被抢占的请求、每个请求重复抢占次数、恢复等待时间、recompute token 数，或 KV offload 的搬运字节数和耗时。

preemption 是系统处理容量压力的一种机制，不是越多越好的性能指标。报告要看它保护了什么、增加了多少重算或等待，以及受影响请求的尾延迟和成功率。

Preemption 指标包括触发次数/原因、被抢占请求、重算 vs 换出、等待/恢复时间、重复计算 token、失败/取消、公平/优先级分布以及对 TTFT/TPOT/吞吐/成本的影响；要按负载/租户/长度切片并与无抢占基线比较，避免只看总吞吐掩盖被饿死或延迟剧增的请求。

## 53.6 请求级 trace

聚合 percentile 告诉你“慢请求存在”，请求级 trace 才能还原它经历了什么。

每条请求 trace 可以记：计划到达时间、客户端实际发送时间、服务端接收时间、入队和首次调度时间、首个输出 chunk、后续 chunk 时间、完成/取消/失败时间、输入输出长度、缓存命中、抢占与恢复次数。

不要把 prompt 明文放进普通 trace。通常 request ID、长度、阶段时间、配置版本和脱敏后的 workload 标签就能支持排障。原始 trace 要设访问权限、保留期限，并避免把每个 request ID 直接作为 Prometheus label，否则高基数会让指标系统本身变成负担。

## 53.7 engine step 级 trace

请求 trace 讲一条请求的经历；step trace 讲某一轮 engine 为什么选择了这批工作。两者用 iteration ID、plan ID 或 trace ID 关联。

一轮 step 至少可以记录：

- waiting/running 数量和 scheduler 耗时。
- 本轮计划及实际处理的 prefill/decode token 数。
- KV 可用容量的前后变化、分配失败、回收和抢占。
- 模型执行是否完成，以及哪些请求进度被成功提交。

例如下面一条 JSONL 只记录数量和事件，不记录用户输入文本：

~~~json
{"iteration":128,"plan_id":"p128","waiting":14,"running":32,"prefill_tokens":160,"decode_tokens":31,"free_blocks_before":9,"free_blocks_after":2,"preempted":1,"forward_ok":true}
~~~

trace 能回答某次 TTFT 上升是否伴随 waiting 积压，某次 TPOT 波动是否与大 prefill chunk 同时发生，或者分配失败前 KV 空间是否持续下降。它本身不证明因果，还需要固定其他条件做对照。

## 53.8 最小指标收集器

教学项目可以先用内存对象收集计数、当前值和样本，再在一次短实验结束后导出。请求级原始 trace 和长期运行的聚合指标最好分开保存。

~~~python
from collections import defaultdict


class Metrics:
    def __init__(self):
        self.counters = defaultdict(int)
        self.gauges = {}
        self.observations = defaultdict(list)

    def inc(self, name, value=1):
        self.counters[name] += value

    def set(self, name, value):
        self.gauges[name] = value

    def observe(self, name, value):
        self.observations[name].append(value)
~~~

在一次小型本地实验里保存原始 observation，便于核对 percentile 算法；服务长时间运行时，不要无限把每个样本存在内存里。生产指标通常使用有界 histogram 或其他聚合结构，request ID 则放到 trace，而不是放进每个时序指标的标签。

计时应使用单调时钟。墙上时钟可能因系统校时而跳变，用它计算同一进程内的持续时间会得到负数或异常值。

## 53.9 benchmark workload 设计

跑 benchmark 前先写出 workload spec：prompt 长度和分布、输出目标长度、请求到达方式、并发上限、共享 prefix 比例、缓存初始状态、超时规则、停止条件及模型采样配置。

测试目的不同，workload 也应该不同。以下场景是一套起点；长度、比例和到达速率要来自目标业务数据或明确的压力测试问题，不能把书里的某组数当成通用线上流量。

### 53.9.1 短请求 baseline

用短输入和短输出先观察基本请求路径：空载延迟、并发上升时的排队、request/s 和输出稳定性。分别记录冷启动后的 warmup 阶段与正式测量窗口。

若基础场景都不稳定，先不要用复杂的共享 prefix 或 KV 压力结果调参。先确认请求生成器、模型输出长度、超时、服务健康和计时边界是否一致。

短请求 baseline 应固定短输入/短输出、并发、模型/硬件/配置，测吞吐/TTFT/TPOT/尾/显存/KV/失败，用于识别固定调度/加载/网络开销和短请求公平；它不代表长上下文或混合负载。后续任何缓存/批/调度优化都应与同一 baseline 比较并说明长度切片。

### 53.9.2 长 prompt 场景

让输入长度明显高于短请求，并把输出长度固定或单独控制，观察 prefill、chunked prefill、KV 分配和首 token 等待。

最好至少包含不同长度档位，而不是所有 prompt 一样长。这样可以看出请求长度变化是否造成延迟突然上升、block 压力或短请求被挤压。若只用随机 token 做合成输入，能控制 token 数，却未必覆盖模板处理、真实 tokenizer 或多模态预处理成本。

### 53.9.3 共享 prefix 场景

生成一组有相同 system prompt、但后续问题不同的请求，再混入一组不共享 prefix 的请求。这样可以同时检查命中收益和未命中路径。

分开测两种起点：

- **cold**：开始测量前清空缓存或重启服务，观察首次计算。
- **warm**：按预定方式预热共享前缀后测量，观察稳定复用。

同一实例上重复跑同一数据集可能把上一轮 prefix cache 带入下一轮。vLLM 的 benchmark 文档明确提示这种缓存复用可能抬高后续测量结果；要么重置缓存，要么将这种 warm-cache 状态作为实验的一部分记录下来。[vLLM cache and benchmark notes](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)

### 53.9.4 长短混合场景

把短请求、长 prompt 和不同输出长度放在同一批到达流中，重点观察短请求 TTFT、长请求等待时间、TPOT/ITL 和尾部延迟。

除了总吞吐，还要看不同请求组的分位数。整体 p50 可能主要反映占多数的短请求，却遮住少数长请求长期饥饿。请求分组应在实验前定义，避免看完数据后再挑一个有利的切分方式。

长短混合场景同时检验批调度、KV/显存、排队与公平：长请求可能占住资源/延迟短请求，短请求频繁进出又增加调度/分配开销。应控制长度分布/到达/并发，报告各长度组与全局的 TTFT/TPOT/p95/p99、拒绝/抢占/失败/成本，检查是否只改善一侧。

### 53.9.5 KV 压力场景

逐步提高并发或上下文长度，使 KV 容量受到压力。这个场景用来验证系统如何处理 allocation failure、eviction、preemption、排队和拒绝。

事先定义成功条件：例如不能发生未处理崩溃，失败请求要被统计，抢占恢复不能漏输出或重复发出，排队和延迟要能被观测。不要以“没有 OOM”作为唯一通过标准；系统也可能用无限等待换来没有 OOM。

KV 压力场景通过接近显存/KV 容量上限的上下文/并发/输出，触发准入、排队、驱逐、swap、recompute、抢占或拒绝；观察哪一层先失效、错误/失败/恢复、尾延迟和公平。需从安全水位逐级加压并留回滚，记录 KV/块/显存/请求状态与捕获的日志。

## 53.10 workload 生成器

先用显式 RequestSpec 描述一条请求，再由生成器安排它什么时候进入客户端。固定随机种子可以让生成出来的请求顺序更容易复现，但不保证 GPU 执行、并行调度或采样结果完全确定。

~~~python
from dataclasses import dataclass
import random


@dataclass
class RequestSpec:
    request_id: str
    scheduled_arrival_s: float
    prompt_tokens: int
    target_output_tokens: int
    shared_prefix_id: str | None


def make_arrivals(count, request_rate, seed):
    rng = random.Random(seed)
    now = 0.0
    arrivals = []
    for index in range(count):
        now += rng.expovariate(request_rate)
        arrivals.append(now)
    return arrivals
~~~

这段代码只示范按平均请求速率生成一组随机间隔的到达时刻。真实 workload 可能是突发的、按时间段变化的，或来自脱敏后的线上 trace；不要看到 Poisson 到达就直接称它等于真实生产流量。

如果 benchmark 需要精确输出长度，必须说明怎样处理 EOS。强制生成到目标长度适合受控负载实验，但可能不同于真实用户请求；允许模型自然停止更真实，却会让输出长度随请求变化。两种实验回答的问题不同。

## 53.11 open-loop 和 closed-loop 压测

这两个名字描述请求是如何发出的，不代表哪种永远“更真实”。

### 53.11.1 closed-loop

Closed-loop 固定同时在途的请求数：某条请求完成后，客户端再补发下一条。它适合观察固定并发下的吞吐、单请求体验和容量变化。

但系统变慢时，完成速度下降，客户端发请求的速度也随之下降。它没有持续按固定速率施加新请求，所以不能单独回答“若流量仍以某个到达率进入，队列会不会持续堆积”。

Closed-loop 压测让客户端在收到响应后再发下一请求，吞吐受服务延迟影响，适合模拟固定并发用户；但可能低估突发/open-loop 排队和过载。需说明并发/思考时间/连接数/负载类型，并与 open-loop/到达分布对照，报告吞吐/延迟/失败/资源，避免把闭环上限当系统容量。

### 53.11.2 open-loop

Open-loop 按预先安排的到达时间发请求，不等前一个请求完成。它适合观察固定 offered rate 下的排队、服务饱和和延迟变化。

要同时记录“计划发送时间”和“客户端实际发送时间”。若压测进程自身忙不过来，客户端可能先积压请求；只从实际发送时刻计时，会把这部分延迟漏掉。客户端 queue time、网络和服务端 queue time 要尽可能分开。

MLPerf 的 Server 场景采用 Poisson 请求到达，Single Stream 则在前一请求完成后发下一个；vLLM 与 SGLang serving benchmark 也都支持受控 request rate 或并发模式。[MLPerf scenario rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)；[vLLM load pattern options](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)；[SGLang serving benchmark](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)

若要声称系统能承受某个请求速率，除设置 open-loop 速率外，还要确认请求生成器、客户端连接数、CPU、网卡和服务端接收能力能持续达到目标。负载器自身到不了目标速率，就不能把结果解释为服务端容量。

## 53.12 参数扫描

先选一个可复现的 baseline，再针对已定位的瓶颈调参数。不要同时改 scheduler、chunk、缓存和并发上限，否则即使结果变化，也不知道是哪项造成的。

每轮至少固定或记录：

- 代码 revision、服务启动参数和依赖版本。
- 模型、tokenizer、量化方式、硬件和并行配置。
- workload 数据、随机种子、输入输出分布和到达模式。
- 缓存冷/热状态、warmup 方法、正式测量窗口。
- 客户端版本、计时边界、指标定义及失败处理。

优先做小规模扫描：先改变一个参数确认方向，再测试相互影响的参数组合。记录每个组合、失败组合和运行次数；参数组合之间的交互可能让“单个参数有效”在真实组合里不再成立。

当前 vLLM sweep 工具支持参数组合、warmup 和重复运行，文档默认对每个组合运行三次。这个默认值说明工具如何工作，不等于三次就足以证明任意系统的改动具有统计意义。[vLLM Parameter Sweeps](https://docs.vllm.ai/en/v0.34.0/benchmarking/sweeps/)

## 53.13 如何比较两次实验

先确认比较公平：baseline 和 candidate 是否使用同一组请求、同一到达计划、同一模型与硬件、同一缓存状态、同一计时定义。任何不同点都要列出来。

按下面顺序看结果：

1. **完整性**：请求是否都完成；超时、失败、取消和拒绝分别有多少。
2. **用户体验**：TTFT、TPOT/ITL、E2E 的分布和不同请求组是否变化。
3. **处理能力**：request/s、input/output tokens/s 是否按同一窗口统计。
4. **系统行为**：队列、batch、KV、prefix 命中、eviction 和 preemption 是否发生预期变化。
5. **可重复性**：重复运行是否呈现相同方向，变化是否大于本轮自然波动。

如果吞吐提高但一部分请求更常超时，就要说明这个配置优化的是哪个目标、牺牲了什么。没有对照组或实验条件不一致时，把结果写成“观察到相关变化”，不要直接说“某参数导致提升”。

## 53.14 常见调参方向

下面的表是排查起点，不是看到某个指标就立刻改某参数。先用 trace 找到耗时位置，再提出一个能被下一次实验验证的假设。

### 53.14.1 TTFT 太高

| 观察 | 优先检查 | 可验证的调整方向 |
| --- | --- | --- |
| 客户端 TTFT 高，服务端接收也晚 | 客户端限流、连接池、网络或压测机负载 | 降低客户端瓶颈，测计划到达与实际发送的差 |
| 服务端接收早，但首次调度晚 | waiting queue、并发上限和准入策略 | 检查调度等待，测试更合理的准入或优先级 |
| 调度及时，首 token 仍慢 | prompt 长度、前缀命中、prefill chunk 和执行时间 | 固定同一 prompt，改变一个 prefill 或 cache 条件 |

别把所有高 TTFT 都归因于 prefill。客户端、tokenization、队列和首个执行 step 都可能占时间。

### 53.14.2 TPOT 抖动大

先确认你测的是每请求 TPOT，还是相邻输出 chunk 的 ITL；如果服务一次推送多个 token，两种值可能明显不同。再关联 step trace，查看 decode 是否被大 prefill、batch 波动、KV 压力或抢占干扰。

若只有客户端看到 ITL 抖动，检查网络、flush 和流式协议；若服务端 token 生成时间也抖动，再检查调度与模型执行。调整 chunk 或 decode 策略后，要确认 TTFT 和吞吐是否付出代价。

### 53.14.3 吞吐低

从工作负载能否到达服务开始排查：压测机 CPU/网络是否饱和，计划 request rate 是否等于实际发送速率，服务端是否有积压。然后再看 batch 大小、模型执行、tokenization、输出处理、KV 等待和 cache 实际复用。

只有 trace 显示 batch 或 token budget 是限制因素时，才试着提高对应上限；若 GPU 在等客户端、数据搬运或 CPU 处理，增大 batch 参数可能没有帮助。

### 53.14.4 preemption 过多

把抢占记录与活跃 blocks、缓存保留 blocks、上下文长度、并发和重复抢占请求关联起来。确认系统是否真的因 KV 不足抢占，还是测试配置、准入和缓存策略让高水位过高。

可以分别测试降低准入并发、限制上下文或输出长度、改变缓存保留、调整 admission control。每次要同时看成功请求速率、延迟、排队和重算成本；单独让抢占数下降不证明整体变好。

Preemption 过多通常说明 KV/显存容量或准入过激、长请求/并发超预算、优先级/租户隔离不当或调度参数不合理；会带来重算/延迟/抖动/公平问题。应看触发原因/被抢请求/重算成本/恢复时间，调整容量/批/准入/块/前缀/抢占阈值，并验证吞吐、尾延迟与公平是否同时改善。

## 53.15 benchmark 报告模板

一次报告要让另一个工程师能看懂条件、复跑工作负载并核实结论。可以使用下面的空模板；没有测过的字段就标为未测，不能填估计值。

~~~text
实验名称：
问题与预期：
日期 / 代码 revision：
服务框架及版本：
模型 / tokenizer / 量化：
硬件 / 并行配置：
客户端与 benchmark 工具版本：

Workload：
数据来源与脱敏方式：
输入/输出长度分布：
到达模式与目标速率：
并发上限：
共享 prefix 与缓存起始状态：
超时、停止和失败处理：
随机种子：

测量边界：
warmup 方法及测量窗口：
TTFT / TPOT / ITL / E2E 定义：
throughput 的计数与时间分母：
请求总数 / 成功 / 失败 / 超时 / 取消：

结果：
请求级分位数及样本数：
request / input token / output token throughput：
queue、batch、KV、prefix cache、preemption：
原始 trace 位置：

与 baseline 的差异：
改善项：
退化项：
重复实验是否一致：
下一步假设：
~~~

报告中保留具体计数和测量窗口。写“TTFT p99 下降”时，要让读者知道样本量、数据集、客户端测量点、缓存状态和重复次数。

## 53.16 最容易犯的 benchmark 错误

1. **只测单请求**：看不到并发调度、排队、KV 压力和竞争。
2. **只看平均值**：慢请求和请求组之间的差异被藏起来。
3. **只看 tokens/s**：用户延迟、失败率和服务目标可能变差。
4. **把 input、output 和 total tokens/s 混为一谈**：不同工作负载的数字不再可比。
5. **只看成功请求**：失败、超时或被拒绝的请求从报告里消失。
6. **把不同工具的 TPOT/ITL 当成同一统计量**：采样粒度和多 token chunk 会改变定义。
7. **没有控制缓存状态**：重复运行可能因 prefix cache 变热而显得更快。
8. **没有 warmup 或测量窗口**：启动、编译或冷缓存污染正式结果。
9. **认为随机种子保证系统完全确定**：它通常只固定请求生成过程，未必固定 GPU 和并行执行。
10. **负载器未达到设定速率却用设定值当结果**：服务端实际收到的 offered load 低于配置。
11. **同时改多个参数**：结果变化无法归因。
12. **把高 GPU 利用率或低抢占数当成目标本身**：它们都不能独立证明用户体验或资源效率改善。

## 53.17 面试高频问题

**问：LLM serving benchmark 你会看哪些指标？**

回答时先讲清客户端用户体验指标，再说明内部指标和测量口径。至少要提 TTFT、TPOT 或 ITL、E2E、成功/失败请求、request/s 和 input/output tokens/s；尾分位数也要与样本数和窗口一起报告。系统侧关联队列等待、调度 token、KV 容量、cache 命中、抢占和执行时间。

**问：为什么不能只看吞吐？**

吞吐上升可能伴随队列更长、首 token 更晚或输出停顿。要根据交互式或离线业务，联合比较延迟分布、完成率或 SLO goodput。

**问：open-loop 和 closed-loop 有什么区别？**

Closed-loop 控制同时在途请求数，某请求完成后才补发；它适合看固定并发下的表现。Open-loop 按计划到达时间持续发请求，适合观察固定 offered rate 下的排队和饱和。两者回答的问题不同，压测时还要检查客户端是否能达到目标速率。

**问：怎样证明 prefix cache 真的有用？**

做 cold/warm 和共享/不共享前缀对照，记录命中 token、实际减少的 prefill 工作、TTFT、KV 占用、淘汰和抢占。命中率提高只是过程指标，不足以单独证明用户收益。

**问：怎样证明参数优化有效？**

固定模型、代码、硬件、workload、缓存状态和统计定义；保留失败请求，进行重复对照；比较目标延迟、吞吐、资源与副作用。若条件不同或样本不足，就报告观察结果和不确定性，不夸大因果。

## 53.18 标准回答模板

面试官问“你会怎么做 LLM serving benchmark 和调优”时，可以按下面顺序回答：

> 我会先确认这次 benchmark 测的是 kernel、engine 还是在线接口，因为它们包含的开销不一样。然后固定模型和代码版本、硬件、tokenizer、请求分布、到达模式、缓存状态及测量窗口。用户侧我会看 TTFT、TPOT 或 ITL、E2E、成功与失败数、request/s 及 input/output tokens/s，并核对具体工具的统计定义；系统侧关联队列、每轮调度、KV 占用、prefix cache 和 preemption。workload 至少覆盖短请求、长 prompt、共享 prefix、长短混合和 KV 压力，再用 open-loop 与 fixed-concurrency 场景回答不同问题。最后从 trace 定位瓶颈，每轮优先改变一个因素，重复对照并记录收益和代价。如果请求量不足以支撑尾分位数，我会明确说明结论边界。

## 53.19 小练习

1. **口径对齐**：找两种 serving benchmark 工具的 TTFT、TPOT、ITL 和 throughput 定义。写出计时起止点、按请求还是按 chunk 采样、吞吐分母及失败请求处理。
2. **补齐 trace**：为一个请求记录计划到达、实际发送、服务端接收、首次调度、首 token、完成、取消或失败时间。说明如何从 trace 分别计算客户端等待、TTFT 和 E2E。
3. **设计负载**：分别设计一个 closed-loop 固定并发场景和 open-loop 固定速率场景。说明它们各自要回答的问题，以及怎样检查负载生成器没有成为瓶颈。
4. **比较 cache**：写出 cold-cache 与 warm-cache 的可复现实验步骤；解释如何避免上一轮缓存污染下一轮。
5. **排查调参**：假设 output tokens/s 上升、TTFT p99 变差且 preemption 增加。列出需要关联的请求与 step 指标，再提出一个可证伪的下一轮实验。
6. **写报告**：用 53.15 的模板记录一次自己运行的 benchmark。若没有 GPU 或 serving engine，可用手造 trace 练习统计口径，但要把模拟结果标成模拟，不能冒充实测。

## 53.20 本章总结

可靠的 benchmark 先定义问题，再固定工作负载和测量边界。它不只记录一个平均延迟或吞吐数字，还要保留请求失败、尾部分布、缓存状态、队列变化和关键 engine step。

调参闭环可以简化成六步：

1. 明确业务目标和可测假设。
2. 固定模型、代码、硬件、workload 和缓存状态。
3. 选择适合问题的到达模式并核实实际负载。
4. 记录用户侧指标、内部指标和请求/step trace。
5. 对照 baseline，检查重复结果和失败请求。
6. 说明收益、代价与结论边界，再决定下一轮。

做到这些，你不只是能报“吞吐提高了多少”，还可以解释为什么改动有效、影响了哪些请求，以及它是否适合目标业务。

## 53.21 研究证据记录

- 本章资料版本、指标口径、证据边界和未验证事项见[研究记录](../../research/book-24-llm-inference-engine/book24-serving-benchmark-evidence-2026-12-09.md)。

## 本章面试题

**Q1：Serving Engine Benchmark 要先定义哪些对象/口径？**
回答要点：模型/权重/版本/精度/量化/引擎/配置/硬件/驱动/拓扑/并行；负载（输入/输出长度/分布/到达/并发/突发/多轮/prefix/工具/取消）；指标（TTFT/TPOT/ITL/E2E p50/p95/p99/吞吐/QPS/并发/显存/KV/失败/成本/质量）；预热/缓存/冷热/种子/时长/重复/统计；场景/脚本/环境/边界。

**Q2：为什么 benchmark 负载必须像真实业务一样建模？**
回答要点：平均/单一长度/QPS 掩盖长尾/突发/并发/多轮/前缀/输出长度/租户/模型/缓存/取消/错误；模型/KV/调度/批/网络行为随分布变；应测真实/多场景/分位数/混合/峰值/增长；合成负载说明假设/偏差/可调，不能只测短固定/饱和吞吐。

**Q3：TTFT/TPOT/E2E/吞吐的指标定义和陷阱有哪些？**
回答要点：起止事件（服务端收请求/首 token/流事件/客户端收）/排队/prefill/网络/tokenizer/分块/工具/流式；TTFT/TPOT 分母/多 token/采样/批/取消；吞吐 tokens/s 总/输出/included prompt/成功/失败；p50/p95/p99/分布/收敛；冷启动/预热/缓存/时钟/采样；定义清楚+同引擎同配置测。

**Q4：KV cache/Preemption/Prefix 等专项指标怎么看？**
回答要点：KV 使用/容量/块/空闲/碎片/共享/COW/引用/前缀命中/长度/驱逐/swap/recompute/抢占次数/被抢请求/恢复延迟/重算 token/批/KV 压力/失败/不公平；不是非黑即白，要关联负载/请求/模型/策略；与 TTFT/TPOT/吞吐/成本一起看，观测/日志/trace/版本。

**Q5：怎样构建调参实验框架？**
回答要点：配置空间/参数（批/序列/块/内存/前缀/调度/chunk/抢占/量化/并行/缓存/编译/内核）；实验控制/随机/重复/固定负载/种子/版本/硬件；指标/日志/原始结果/统计/失败/环境；自动化/采样/停止/资源/成本；实验追踪/对比/可视化/回放/可复现/结论/边界。

**Q6：为什么只测最大吞吐/单点曲线会误导？**
回答要点：吞吐峰值可能伴随排队/尾延迟/失败/长输出/KV 满/不公平/成本/质量退化；不同 SLO/负载下最优不同；需 Pareto/服务曲线/SLO 约束/多场景/分位/成本/资源/失败/公平；压测/回归/灰度；不能只选最高值/单次。

**Q7：Benchmark 的统计/重复/置信/稳定性怎么处理？**
回答要点：预热/冷热/缓存/队列/多轮/随机/种子；多次重复/独立运行/样本量/置信/方差/离群/分布/漂移；机器/GPU/网络/邻居/温度/降频/环境；报告方法/原始数据/失败；对比需同条件/配对/显著性；避免 cherry-pick/最高一次/无方差。

**Q8：Benchmark 结果怎样用于调参/发布/回滚？**
回答要点：定位瓶颈/阶段/资源/参数/交互/负载；给假设/改动/预期/实验；验证 SLO/吞吐/成本/质量/失败；回归/灰度/小流量/生产观察/告警/回滚；文档/版本/配置/脚本/复现步骤/边界；不一次改多因素/只凭一次测试上线。

**Q9：压测环境/工具/安全要注意什么？**
回答要点：隔离/同硬件/同模型/同配置/版本/驱动/网络/存储；监控采样/日志/指标不影响被测/开销；数据/模型许可/隐私/日志脱敏/租户隔离；压测工具/客户端瓶颈/连接/网络/时钟/资源/脚本；生产压测需授权/限流/风险/回滚/通知；不泄露敏感/不压垮共享。

**Q10：面试中怎样设计 serving engine benchmark？**
回答要点：明确目标/SLO/负载/场景/约束→指标/口径/成功/分位→环境/模型/配置/版本/预热/缓存/种子→场景矩阵/压力/长尾/多轮/故障→工具/采集/统计/重复→调参/对照/瓶颈/决策→回归/灰度/回滚/报告/边界；给假设/例子/未验证，不报单一最高分。
