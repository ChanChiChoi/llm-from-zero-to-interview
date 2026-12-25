# 第 15 章：压测 TTFT、TPOT、吞吐和显存

前面几章已经把 MiniEngine 接到了请求队列、token streaming 和 HTTP API。本章不再增加一个模型算法，而是回答上线前绕不开的问题：用户等首段文字要多久？后续输出稳不稳？并发上来后队列和显存怎样变化？测出来的问题该从哪一层查？

先记住一条工作顺序：

```text
定义要模拟的请求 -> 记录每个请求的时间点 -> 统计延迟与吞吐
-> 观察队列和显存 -> 对照 workload 找原因 -> 把实验条件写进报告
```

压测结果不是模型的固定属性。换了输入长度、输出长度、到达方式、streaming 设置、模型版本或 GPU，结果就可能改变。读者要能说明“这个数字是在什么条件下测出来的”，再讨论它代表什么。

## 15.0 本讲范围与资料

本章沿用第十二章 `RequestState` 的 engine 时间点和第十三、十四章的 streaming / HTTP 路径。我们会区分服务内部的 engine TTFT 与压测客户端实测 TTFT，分开统计 request throughput、output token throughput、TPOT 和客户端事件间隔，并通过 PyTorch allocator 指标与 engine KV 指标判断显存变化。

研究资料提供的是具体实现和测量口径示例，不是所有服务必须照搬的唯一标准：

1. vLLM 文档同时列出 TTFT、request queue、prefill、decode、running/waiting requests、KV cache usage、TPOT 和 inter-token latency，并明确 ITL 与 request-level TPOT 在特定情况下不同。
2. NVIDIA 的 GenAI-Perf 文档说明 client send 到 first response、request latency、token throughput 等测量方式；其 Triton 文档已提示 GenAI-Perf 工具迁移到 AIPerf，因此工具版本和维护状态要在实际项目中复核。
3. PyTorch 文档区分张量当前占用的 `allocated`、caching allocator 管理的 `reserved` 和峰值统计；CUDA 运算默认异步，测量 GPU 运算时间时需要用同步或 CUDA events 选择正确边界。
4. MLPerf Inference 的规则展示不同场景使用不同 query 到达模式；例如其 Server 场景按 Poisson 分布生成请求。这说明到达模式必须写进 workload，不能把一种模式当作普遍答案。
5. Hugging Face Transformers 的 Cache 文档展示常见 KV 张量按层保存 K、V 和序列维；实际模型可使用不同 cache 类型、滑动窗口或其他布局。

参考资料：

- [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)
- [NVIDIA GenAI-Perf 指标说明](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) 与 [AIPerf 项目](https://github.com/ai-dynamo/aiperf)
- [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) 与 [CUDA 异步执行和计时](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)
- [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- [Transformers Cache explanation](https://huggingface.co/docs/transformers/v5.15.1/cache_explanation)

本章示例用于说明测量和分析方法，没有运行 MiniEngine、真实模型或 benchmark，也没有报告本地测得的性能值。

## 15.1 压测要回答什么问题

假设一个同事说：“接口可以用了，平均每秒 20 个请求。”这还不足以判断服务能否满足业务。你还要问：这些请求的 prompt 多长？平均生成多少 token？客户端是否开 stream？这 20 个请求是在一个用户发出的，还是很多用户同时发出的？最慢的那一批请求要等多久？

一次有用的压测至少要回答这些问题：

1. 从客户端发送请求到收到第一段非空文本，TTFT 的 p50、p95、p99 是多少？
2. 第一个输出之后，生成速度是否平稳？服务报告的是 TPOT，还是客户端收到 SSE 事件的间隔？
3. 请求吞吐和 output tokens/s 分别是多少？测试期间请求长度分布是什么？
4. 并发增加时，waiting queue、活跃请求、拒绝率和超时率怎样变化？
5. GPU memory 的当前值和峰值是多少？engine 自己报告的 KV cache 使用量是否同步变化？
6. 慢在客户端、HTTP/API、排队、prefill、decode 还是输出链路？哪些观测能支持这个判断？

压测的目标不是把所有数字压成一个“总分”，而是建立一条可以复查的解释链：给定这组 workload，用户看到怎样的延迟，系统消耗了哪些资源，瓶颈证据在哪里。

## 15.2 指标定义回顾

先用一个请求的时间线说清楚测量点：

```text
客户端发送请求
  -> API 收到、解析并 tokenize
  -> engine 接收并排队
  -> prefill 开始
  -> engine 采样出首 token
  -> streamer 形成可见 delta
  -> 客户端收到首个非空 delta
  -> 后续 token/delta 到达
  -> finish 到达，响应结束
```

这条时间线里至少有两种“首 token”：engine 内部已采样的 token，以及客户端实际收到的可见文本。两者之间还隔着 detokenization、事件队列、HTTP 写出、代理和网络。

| 指标 | 直白解释 | 建议记录位置 |
| --- | --- | --- |
| Engine TTFT | 请求进入 engine 到 engine 产出第一个 token | engine 单调时钟 |
| Client TTFT | 压测客户端开始发送，到收到第一个非空文本增量 | 同一客户端的单调时钟 |
| Queue wait | engine 收到请求到开始处理 prompt | engine 单调时钟 |
| E2E latency | 客户端发出请求到收到终止响应 | 同一客户端的单调时钟 |
| TPOT | 一个请求从首个输出 token 到最后一个输出 token 的平均间隔 | request-level token 时间戳或服务指标 |
| ITL / event gap | 连续两个输出事件抵达客户端的时间差 | 客户端事件时间戳 |

第十二章的 `arrival_at` 在 MiniEngine 收到并入队时写入，所以它不包括 HTTP 接入和 API tokenization。沿用该字段时，engine TTFT 可写成：

```text
engine_ttft = first_token_at - arrival_at
```

客户端 TTFT 则是客户端自己计时：

```text
client_ttft = first_nonempty_delta_received_at - request_sent_at
```

request-level TPOT 的常见定义是把首个 token 之后的生成时长，平均分到其余 token 间隔上：

```text
request_tpot = (last_output_token_at - first_output_token_at) / (output_token_count - 1)
```

只有输出 token 数大于 1 时，这个定义才有分母。教学统计默认把只有 0 或 1 个输出 token 的请求从 TPOT 分布中排除，并单独报告数量；不要把“没有 token 间隔”伪装成一次真实的 0 ms 样本。

`event gap` 不总等于 TPOT。一次 SSE delta 可能合并多个 token，tokenizer 也可能暂时没有形成可显示文本。vLLM 文档就区分了每个流式输出事件间隔的 ITL 与每个请求聚合的 TPOT；选指标前先读清具体工具如何计数。

即使都叫 TPOT，具体实现的端点也可能不同。vLLM 当前文档用 `(end-to-end latency - TTFT) / (output token 数 - 1)` 记录 per-request TPOT，并说明 benchmark 统计可能排除输出不超过一个 token 的请求；本章用首末 token 时间戳说明直觉，并默认把没有 token 间隔的请求排除。报告时应写出采用哪种边界和单 token 请求如何处理。

若服务会过滤内部 reasoning、特殊 token 或工具调用内容，engine 生成的第一个 token 也可能早于第一个用户可见文本。接口要说明测的是 first token 还是 first non-empty content，不能只写 TTFT 而不交代观测事件。

例如，客户端在 0 ms 发出请求，engine 在 50 ms 收到，70 ms 开始 prefill，160 ms 采样出首 token，205 ms 收到第一段非空文字，900 ms 收到 finish。engine TTFT 是 110 ms，client TTFT 是 205 ms。这里的数字只是演算示例，不是性能结果。

## 15.3 在 RequestState 中记录时间

第十二章已经给 `RequestState` 加了 `arrival_at`、`prefill_started_at`、`first_token_at` 和 `finished_at`。为了计算 request-level TPOT，再加一个输出 token 时间戳列表，并让首个 token 和完成时间使用同一单调时钟。

下面是对第十二章初始化和 `append_token()` 的补充，不是另起一套 RequestState：

```python
import time


# 在 RequestState.__init__ 中增加：
self.output_token_times = []


# 在 append_token() 中，token_id 已采样并准备写入 output_ids 时：
token_at = time.monotonic()
self.output_ids.append(int(token_id))
self.output_token_times.append(token_at)

if self.first_token_at is None:
    self.first_token_at = token_at

# 原有 EOS / max_new_tokens 判断完成后：
if self.finished:
    self.finished_at = token_at
```

所有生成 token 都经过 `append_token()`，所以 prefill 产出的首 token 和 decode 后续 token 都能进入同一条时间序列。若 `max_new_tokens=0`，请求没有输出 token；第十二章的 `MiniEngine.submit()` 会把它作为立即完成请求处理，完成时间应在那个提交路径记录。

`time.monotonic()` 不会因系统时钟校时而倒退，适合计算同一运行环境中的间隔。它的绝对起点没有业务意义，报告保存的是相减后的时长，不是拿这个值当日期。若需要整数纳秒，可以使用 `time.monotonic_ns()`，但同一组埋点要统一单位。

## 15.4 在 engine 中埋点

同一个请求在 engine 侧按下面的时机记录：

| 代码位置 | 写入内容 | 可用于分析什么 |
| --- | --- | --- |
| `MiniEngine.submit()` 接收请求时 | `arrival_at` | engine 收到到开始 prefill 的队列等待 |
| scheduler 选择请求、开始 prompt forward 前 | `prefill_started_at` | 排队结束和 prefill 开始的边界 |
| `append_token()` 记录首 token 时 | `first_token_at` | engine 首 token 路径，不含网络交付 |
| 每次 `append_token()` | `output_token_times` | request-level token 间隔 |
| 请求结束或取消清理时 | `finished_at` | engine 内请求生命周期结束 |

这些时间点要和已有执行路径一致。不要把 `first_token_at` 放在 API 读到事件的地方，再把它命名为 engine token 时间；也不要把 HTTP 写出时间冒充 GPU 采样完成时间。

客户端还要自己记另外两个点：开始发 HTTP 请求的 `request_sent_at`，以及读到首个非空 delta 的 `first_delta_at`。它们最好在压测 client 里由同一单调时钟计算。客户端与 engine 位于不同机器时，不要直接拿两边的单调时钟绝对值相减；分别计算各自的持续时间，跨机器分段归因则通过带时钟同步条件的 tracing/span 完成。

对外服务的 TTFT 应优先从真实客户端视角测一次，因为用户看到的是 response 到达时间。engine 的 TTFT、queue wait、prefill time 用于解释客户端总时延中哪些部分变慢。只测内部 CUDA kernel 会漏掉排队、tokenizer、HTTP、代理和客户端读取。

## 15.5 统计分位数

平均值会把一组不同体验的请求压在一起。比如大多数请求很快，少数超长 prompt 在队列里等很久，平均值可能看起来尚可，但用户仍会遇到明显卡顿。

- **p50**：一半样本不超过这个值，可以当作中位体验。
- **p95**：95% 样本不超过这个值；剩下约 5% 更慢。
- **p99**：99% 样本不超过这个值；看最慢的一小批请求。

计算分位数要记录样本数量和算法。一个简单的 nearest-rank 实现可以这样写：

```python
from math import ceil


def nearest_rank(values, percentile):
    if not values:
        return None
    if not 0 < percentile <= 100:
        raise ValueError("percentile 必须在 (0, 100] 范围内")

    ordered = sorted(values)
    rank = ceil(percentile / 100 * len(ordered))  # rank 从 1 开始
    return ordered[rank - 1]
```

不同 benchmark 工具可能使用不同的 quantile 算法，边界样本也可能按插值处理，所以两个 p99 要先对齐算法和样本集合。

报告延迟分位数时，还要同时写完成请求数、失败数、超时数和取消数。若只统计成功请求，负载很高时失败得越多，留下来的成功请求反而可能显得越快。超时请求不应悄悄丢掉；报告它们的数量和超时门限，若业务 SLO 把超时视作违约，也要将其纳入 SLO 违约率。

## 15.6 统计 tokens/s

QPS 回答“每秒结束多少个请求”；output tokens/s 回答“这段时间总共生成多少 token”。二者不能互相代替。若一个系统每秒完成 10 个短回复，另一个每秒完成 5 个长回复，QPS 高低不能单独说明哪个生成能力更强。

常见的整体吞吐口径是：

```text
request_throughput = benchmark 内结束的最终响应数 / benchmark duration
output_token_throughput = benchmark 内生成的 output token 总数 / benchmark duration
input_token_throughput = benchmark 内处理的 prompt token 总数 / benchmark duration
```

NVIDIA GenAI-Perf 文档使用“benchmark 期间总输出 token 数除以 benchmark duration”报告整体 output token throughput；工具也单独报告每请求 latency 和请求吞吐。工具实现和版本会变化，但这个区分很重要：分子、分母和 benchmark 区间必须写清楚。

对于固定请求数的教学压测，可以把 warmup 排除后，从第一条测量请求实际发出开始计时，到最后一个结果或错误返回为止；分子统计这批请求的 token 数。对于固定时长的到达率测试，则应明确是按 load-generation 窗口统计，还是把窗口结束后的 drain 时间也包含在 benchmark duration 中。不同工具的窗口规则可能不同，不要只抄一个 tokens/s 数字。

另有一种指标是单用户生成速率或每请求生成速率，它描述一个请求在自身 generation 阶段的速度；它不等于全服务并行生成的 output tokens/s。报告名称要写全，避免把系统总吞吐误称为用户体验速度。

## 15.7 统计 queue 和 active requests

请求在队列里等也会拉高 TTFT。第十二章的 MiniEngine 可以观察 `waiting_queue`、`inflight` 和 `decode_groups`，并按 RequestState 的状态统计 WAITING 与 RUNNING 请求。

```python
waiting_count = len(engine.waiting_queue)
inflight_count = len(engine.inflight)
decode_group_count = len(engine.decode_groups)

running_count = sum(
    request.status == "RUNNING"
    for request in engine.inflight.values()
)
```

这些数在某一时刻表示当前状态，适合作为 gauge。`queue_wait` 是每个请求经历的时间，适合按请求记录并统计分位数；准入拒绝、超时和完成数则是计数器。不要把“压测结束时 queue length 为 0”当成测试期间没有排队。

生产引擎通常还会暴露类似 vLLM 的 waiting/running 请求数、request queue time、prefill/decode 时间和 KV cache 使用率。这些指标有助于定位，但名字相似不保证计时起点完全相同；比较之前要看目标版本的指标说明。

如果 TTFT p99 升高，同时 per-request queue wait 也升高，排队是一个有证据支持的方向；如果 queue wait 正常但 prompt 很长、prefill time 上升，就应继续查 prefill 和模型配置。单个队列 gauge 与某个尾延迟同时变坏，只能提供线索，还不能单独证明因果。

## 15.8 显存观测

PyTorch 的 CUDA allocator 提供几种不同角度的数字：

- `memory_allocated()`：当前由 PyTorch 张量实际占用的显存。
- `memory_reserved()`：PyTorch caching allocator 当前管理的显存，可能包括已释放张量后留作复用的块。
- `max_memory_allocated()`：从上次重置峰值统计后，张量占用达到的高水位。
- `max_memory_reserved()`：同一统计范围内 allocator 管理显存的高水位。

下面的代码测量一轮 benchmark 的 peak allocated/reserved。先完成 warmup，再同步一次并重置峰值；负载结束后再同步一次，然后读取结果。不要在每个 token 间隙插入 `torch.cuda.synchronize()` 当作默认测法，那会改变本来异步执行的节奏。

```python
import torch

GIB = 1024 ** 3

# 模型已经加载，warmup 也已经结束。
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

# 在这里运行完整 benchmark；不要为每个 token 单独同步。
run_benchmark()

torch.cuda.synchronize()
allocated_gib = torch.cuda.memory_allocated() / GIB
reserved_gib = torch.cuda.memory_reserved() / GIB
peak_allocated_gib = torch.cuda.max_memory_allocated() / GIB
peak_reserved_gib = torch.cuda.max_memory_reserved() / GIB
```

这里用 `GiB`，因为除数是 `1024 ** 3`；若报告写 GB，应按十进制 `1000 ** 3` 换算。`nvidia-smi` 的设备总量还可能包含非 PyTorch allocator 的分配和 CUDA context；PyTorch profiler 也看不到所有由外部 CUDA API 或 runtime 直接申请的显存。对 serving engine 还要看它自己的 KV cache pool/blocks 使用率。

请求结束后 `allocated` 是否回到基线，要结合 engine 是否保留 cache pool、Python 对象是否仍引用张量、allocator 行为和请求状态一起判断。`reserved` 维持高位可能只是缓存供后续复用，不足以证明 cache 泄漏。`empty_cache()` 只能释放未被活跃张量占用的缓存块，也不能替代请求级 KV 清理。

## 15.9 KV Cache 显存的直觉压测

先从一个 token 的 cache 看起。标准 attention 每层会为每个 KV head 保存一份 key 向量和一份 value 向量；序列里每多一个需要保留的位置，就会多保存这些向量。对常见稠密 KV cache，单卡上每条序列每个缓存 token 的理想化字节数可以按下面的步骤估算：

```text
2 份 (K 和 V)
× layer 数
× 每层 KV head 数
× 每个 head 的向量宽度
× 每个数值占用的字节数
```

例如，仅为演算，假设 32 层、每层 8 个 KV head、head_dim 为 128、每个值 2 bytes，缓存 4096 个 token 位置：

```text
2 × 32 × 8 × 128 × 2 × 4096
= 536,870,912 bytes
≈ 512 MiB
```

这只是结构估算，不是整张 GPU 的实际显存，也不是准入保证。真实实现还受 tensor parallel 切分、KV head 布局、block 对齐、prefix sharing、sliding-window/hybrid cache、缓存 dtype 和 allocator 影响。Hugging Face 文档中的常见 Cache 张量按层含有 K/V 与序列维；不同 cache 类型会改变序列维的增长和保留方式。

做实验时固定模型、prompt token 数、输出上限、cache dtype 和 cache 配置，再逐步增加未完成并发。每一档都同时记录 engine 的 KV cache 使用率、请求数、allocated/reserved、峰值和 OOM/拒绝。并发与总缓存 token 数相近时，KV 需求通常会增加；若引擎按 block 分配、复用 prefix 或窗口裁剪，增长曲线不会是简单直线。

这个实验回答“模型能够加载后，还剩多少空间容纳并发请求”。它不能单靠 PyTorch allocated 值推导安全并发数；容量结论必须用目标 engine 的 cache 管理方式和真实负载验证。

## 15.10 Workload 设计

Benchmark workload 是性能结论的一部分。只给请求数和并发数，没说明 prompt/output 长度和 stream 行为，别人无法复现，也无法判断负载是否像目标业务。

| 需要固定或记录的项目 | 为什么影响结果 |
| --- | --- |
| 模型 ID、revision、dtype、量化方式 | 改变计算、权重和 KV 资源 |
| tokenizer 与 chat template | 改变实际 prompt token 数和生成文本 |
| 输入长度分布及其分位数 | 影响 tokenization、prefill 和 KV 使用 |
| 输出长度分布及停止条件 | 影响 decode 轮数和总 token 吞吐 |
| 到达模式、请求率、并发上限 | 决定 waiting queue 和服务工作点 |
| streaming 开关和客户端读取速度 | 影响首 delta 与输出链路 |
| prefix/cache 命中状态 | 可能改变 prefill 或 cache 分配 |
| warmup、测量时长、失败和 timeout 处理 | 决定样本和 benchmark 窗口 |
| GPU 型号、数量、互联、driver/CUDA 和软件版本 | 决定运行环境和结果可复现性 |

教学 workload 可以先准备三组输入：短 prompt/短输出、中等 prompt/中等输出、长 prompt/长输出；再加入一组混合比例，检查长度差异怎样影响同一服务的排队和尾延迟。具体 token 数要按目标业务或测试目的选，不要把某一组数字写成“行业标准”。

如果目标场景有真实请求分布，优先使用脱敏后可公开的长度/到达统计或确定性 trace；若用合成数据，记录 tokenizer、分布形状和随机种子。重复实验时保持相同输入集合和服务器配置，若开关 prefix cache，也要把 cache 初始状态写清楚。

## 15.11 到达模式

两种常见压测方式会给系统带来不同压力。

**固定并发**：保持大约 N 个请求同时在飞；某请求完成后，再发下一个。它适合观察系统在不同并发工作点的吞吐与延迟。服务越快，客户端自然会发得越快，所以它不是固定 QPS。

**固定请求率**：客户端按设定的每秒请求数独立发请求。若发送节奏不因响应变慢而放缓，服务处理不过来时 waiting queue 会增长，能看到过载和尾延迟。Poisson 到达是固定请求率之外的一种随机到达模型；MLPerf Inference 的 Server 场景使用 Poisson query generation，但这是该 benchmark 的规则，不是所有业务必须采用的流量模型。

还可以做突发和阶梯压测：短时间提高到达率看积压与准入；逐档提高并发或请求率，观察 TTFT、TPOT、拒绝率和 GPU cache 使用在什么区域开始恶化。

报告必须写明“固定并发”还是“固定请求率”、客户端如何处理未完成请求，以及压测达到目标请求率没有。一个只在客户端本地队列里积压、实际上没有把请求发到服务器的脚本，不能代表服务器承受了目标负载。

## 15.12 一个最小压测脚本思路

下面用流式客户端说明三个容易混淆的时间点。`client.stream_generate()` 是适配器接口，假设它把第十四章 SSE 解析成 `delta`、`finish` 等事件；本段是静态示意，不是绑定某个 HTTP SDK 的可运行脚本。

```python
import time


def measure_one(client, prompt):
    sent_at = time.perf_counter()
    first_delta_at = None
    last_delta_at = None
    delta_gaps = []
    text_parts = []
    finish_reason = None
    error = None

    try:
        for event in client.stream_generate(prompt):
            received_at = time.perf_counter()

            if event["event"] == "delta":
                delta = event["data"].get("delta", "")
                if not delta:
                    continue
                if first_delta_at is None:
                    first_delta_at = received_at
                if last_delta_at is not None:
                    delta_gaps.append(received_at - last_delta_at)
                last_delta_at = received_at
                text_parts.append(delta)

            elif event["event"] == "finish":
                finish_reason = event["data"].get("finish_reason")

            elif event["event"] == "error":
                error = event["data"].get("code", "stream_error")
                break
    except Exception as exc:
        error = type(exc).__name__

    finished_at = time.perf_counter()
    return {
        "sent_at": sent_at,
        "finished_at": finished_at,
        "client_ttft": (
            None if first_delta_at is None else first_delta_at - sent_at
        ),
        "client_e2e": finished_at - sent_at,
        "delta_gaps": delta_gaps,
        "text": "".join(text_parts),
        "finish_reason": finish_reason,
        "error": error,
    }
```

`delta_gaps` 是客户端看到的相邻非空事件间隔，不应自动命名为 token-level TPOT。若事件可能包含多个 token，要从服务端拿逐 token 时间，或使用工具定义的 ITL/TPOT 口径。输出 token 数优先使用 API 的 usage；若接口没提供，只能用匹配的 tokenizer 对结果计数，并在报告里注明它可能与引擎实际输出 ID 数不同。

用线程池跑固定并发时，在 worker 真正准备发请求前开始记录 `sent_at`。压测总时长则从第一条实际发送到最后一条结果收完。固定请求率的开放式发送需要独立按时钟安排发出时刻，不能用“一个请求结束后再开始下一个”的线程池循环假装固定 QPS。

性能工具能减少客户端实现误差。NVIDIA 维护的 AIPerf 文档提供并发、请求率、trace replay、warmup 等测量入口；GenAI-Perf 文档仍可用来理解其公开指标口径，但页面已提示迁移工具。使用前先核对工具版本、服务协议和输出指标定义，不要只照抄命令行名称。

## 15.13 如何分析压测结果

先对照同一请求的细分时间和同一时间段的系统状态，再提出下一项验证。下面是常用的排查起点：

| 观测 | 可优先检查 | 还需要什么证据 |
| --- | --- | --- |
| Client TTFT 高，engine queue wait 也高 | 到达率、准入容量、scheduler 饥饿 | 同一批 request ID 的 queue wait 与调度记录 |
| Client TTFT 高，queue wait 低，长 prompt 占比高 | tokenizer、prefill、上下文和 cache 命中 | prompt token 数、prefill time、服务端首 token 时间 |
| Engine TTFT 正常，客户端首 delta 晚 | detokenizer、stream queue、HTTP flush、代理与网络 | 事件入队、写出、客户端接收的阶段时间戳 |
| TTFT 正常，但 request TPOT/客户端事件间隔变大 | decode batch、KV cache 访问、GPU 繁忙、慢客户端 | 服务端逐 token 时间、queue backlog 和客户端 delta 时间 |
| Output tokens/s 高但 p99 TTFT 不达标 | 总吞吐与交互延迟的工作点冲突 | 同一 workload 下的并发扫描和延迟分布 |
| allocated、reserved 或设备总显存持续上升 | live tensor 引用、engine cache pool、外部 CUDA 分配 | PyTorch memory snapshot、engine KV 指标、设备遥测 |

这张表给的是“先查哪里”，不是看到一个数字就能直接下结论。例如，TTFT p99 和 queue length 同时变高，并不能证明 scheduler 一定是唯一根因；长 prompt、客户端速率、engine admission 和 cache 资源都可能参与。

做归因时一次只改变一个重要因素：保持模型和 workload 不变，改变并发或调度配置；或者固定并发，只替换 prompt 长度分布。先确认指标变化跟着哪个因素走，再决定改系统哪一层。多个因素同时变更会让结果很难解释。

## 15.14 最小框架的预期瓶颈

这几章实现的是用来学习状态流转的 MiniEngine，不具备完整生产 benchmark 的能力。对照代码结构，可以预期有这些限制：

1. 固定 DecodeGroup 不做生产级连续 batch 重排，完成请求可能继续占用组内占位和 cache 管理路径。
2. 没有真正的 KV block manager、抢占、重算或复杂 cache 共享，显存实验不能代表 vLLM/SGLang 等系统的实际行为。
3. scheduler 使用教学预算和有限准入，不具备按 token、租户、KV cache 与 SLO 联合控制的完整策略。
4. 教学 TextStreamer 完整解码历史再求差分，会增加额外工作；慢客户端的事件队列也使用简化策略。
5. Python API 与 engine bridge 是单进程教学结构，尚无部署级故障恢复、代理调优、统一 telemetry 和客户端负载生成器。

这些是从当前实现边界推出来的限制，不是本地 benchmark 已观察到的性能结果。压测报告不能写成“MiniEngine 的真实 TTFT 是某个数字”，除非在确定的机器、模型、依赖版本和 workload 上实际运行并记录。

## 15.15 报告模板

一次可以复查的报告至少包含：

```text
测试目的：检查某并发工作点的交互延迟 / 找服务容量拐点
服务版本与配置：代码版本、engine/API 参数、cache 配置、streaming 状态
模型：模型 ID 与 revision、dtype、量化方式、tokenizer 和 chat template
硬件：GPU 型号/数量、互联、主机、driver/CUDA、PyTorch/engine 版本
Workload：输入和输出长度分布、到达模式、请求率/并发、seed、超时和停止条件
测量窗口：warmup 如何处理、开始/结束点、是否计入 drain、request 数

成功/错误/超时/取消数量：...
输入与输出 token 统计：...
Client TTFT p50/p95/p99：...
Engine TTFT、queue wait、prefill：...
Request TPOT 与 client delta gap：...（注明定义和样本数）
E2E latency p50/p95/p99：...
Request throughput / output tokens/s：...（注明分子与 duration）
Waiting/running requests、queue wait、拒绝率：...
Allocated/reserved/peak memory、engine KV cache usage：...

观察：...（事实）
判断：...（根据哪些观测做出的推断）
下一步验证：...
```

把“观察”和“判断”分开写。例如，“queue wait p99 上升”是测量结果；“admission 过宽导致尾延迟增加”是需要更多证据支持的解释。

## 15.16 常见误区

**误区一：只看 QPS。** LLM 请求长度差异大，QPS 不反映 token 工作量。还要报告输入/输出 token 分布和 output tokens/s。

**误区二：TPOT、ITL、SSE event gap 是同一个数。** request-level 平均 token 间隔和客户端相邻事件间隔在事件合并或缓冲时不同；名称要与采样粒度匹配。

**误区三：engine 首 token 时间就是用户 TTFT。** engine 采样后还有 detokenization、队列、HTTP、代理和网络。用户体验要由客户端端到端测量。

**误区四：只跑短 prompt。** 这类 workload 无法说明长 prompt 对 prefill、上下文和 KV cache 的影响。

**误区五：p99 越精确越可信。** 如果样本很少，尾部只有少数观测点；报告 p99 时也要报 N、失败数和算法。

**误区六：GPU 利用率高就是服务好。** 设备可能很忙，但等待队列、TTFT、超时或慢客户端仍可能不达标；利用率需要和用户侧指标一起看。

**误区七：reserved 高就是显存泄漏。** PyTorch allocator 可以保留可复用显存；还要看 allocated、engine KV cache、请求清理和设备级总量。

**误区八：GPU 函数返回就代表 kernel 跑完。** CUDA 默认可能异步执行；测 GPU 区间要选同步或 CUDA event 边界。反过来，在每个 token 后强行同步也会改变被测系统。

**误区九：没有写负载就能比较 tokens/s。** 长度分布、到达方式、streaming、缓存命中和测量窗口都会改变结果。报告不完整时，结论只能适用于自己那次未说明的实验。

## 15.17 面试追问

**问：为什么 LLM serving 不能只报 QPS？**

答题顺序：每个请求的输入和输出 token 数可能差很多；prefill、decode 和 KV cache 消耗也不同；所以要一起报告长度分布、TTFT、TPOT、output tokens/s、队列和显存。最后指出这些指标分别回答用户体验、系统工作量和资源约束。

**问：engine TTFT 和 client TTFT 有什么区别？**

答题顺序：engine TTFT 从请求进入 engine 到首 token 可用；client TTFT 从客户端发请求到收到首个非空文本。中间还有 API、detokenization、事件队列、HTTP、代理和网络。用客户端指标看体验，用服务端分段指标做归因。

**问：TPOT 和 ITL 一定一致吗？**

答题顺序：TPOT 常按一个请求首末 token 的间隔做平均；ITL 记录相邻输出事件的间隔。若一个事件合并多个 token、事件输出延迟或统计聚合权重不同，两者就会有差异。先确认目标 benchmark 的定义。

**问：如何设计能复现的压测？**

答题顺序：固定模型/版本和硬件，记录 tokenizer、输入输出长度分布、到达模式、并发或请求率、streaming、cache 初始状态、warmup、时长和错误策略；报告分位数、样本数及统计窗口。

**问：allocated 降了但 reserved 没降，是否泄漏？**

答题顺序：不一定，reserved 包含 PyTorch caching allocator 管理的可复用块；再看 allocated、engine KV cache 使用率、请求是否仍持有引用和设备总显存。若 PyTorch 数字无法解释设备占用，检查外部分配或用 memory snapshot/NVML 类遥测。

**问：TTFT p99 高但 TPOT 正常，先查什么？**

答题顺序：查 per-request queue wait、prompt 长度、prefill time、tokenization、准入和 cache hit；再区分 engine 首 token 与客户端首文本之间的延迟。不能只根据 p99 一项就断言 GPU 算力不足。

**问：怎么找系统吞吐与交互体验的拐点？**

答题顺序：使用固定 workload，逐档提高 concurrency 或 request rate；每档看系统 output tokens/s、client TTFT/TPOT 分布、队列、拒绝、错误和 KV 使用；根据业务 SLO 选择工作点，而不是只挑总吞吐最高的一档。

## 15.18 小练习

1. 给第十二章的 `RequestState` 加上每个输出 token 的单调时间戳。用手算检查一个 4-token 请求的 engine TTFT、E2E 和 request-level TPOT。
2. 改写一个压测 client，使它记录 request sent、first non-empty delta 和 finish 三个时间；把客户端 delta gap 标成事件间隔，不要直接叫 token TPOT。
3. 准备短、中、长三组 prompt/output workload，分别做固定并发和固定请求率压测。写下每种到达模式回答的问题。
4. 对每个工作点统计成功、错误、timeout 和取消数，以及 TTFT/TPOT 的样本数与 p50/p95/p99。
5. 在固定 prompt 和输出长度下增加并发，记录 `memory_allocated`、`memory_reserved` 和 engine 的 KV cache 使用指标。用公式估算和实测差异解释 cache 分配方式、共享、allocator 或外部显存。
6. 构造“TTFT 高但 TPOT 正常”的结果表，列出至少三条候选原因和各自需要的下一项测量。
7. 给一份 benchmark 报告加上模型 revision、输入/输出长度分布、测量窗口、tokenizer、streaming 和错误数，判断原来的性能结论哪些仍可比较。

## 15.19 本章小结

压测要把请求生命周期拆开看：engine 内部的队列和首 token 时间帮助定位服务阶段，客户端 TTFT 和 E2E latency 表示用户实际等待，TPOT 和 ITL 需要按各自样本粒度解释，output tokens/s 则要和 workload 与 benchmark duration 一起报告。

显存也要分层观察：PyTorch allocated、reserved 和 peak 不是同一个数字，engine KV cache usage 更接近请求缓存池的占用；模型能加载并不说明并发请求一定放得下。用固定 workload 做逐档实验，配合队列、cache、错误和尾延迟，才能找到可解释的容量边界。

本章没有给 MiniEngine 编造性能结果。后续章节转向真实推理系统架构时，可以把这里的指标和报告口径带过去，再按对应 engine 的版本文档解释它的调度、KV cache 和 benchmark 实现。

## 本章面试题

**Q1：压测推理引擎要固定哪些变量/环境？**
回答要点：模型/权重/版本/精度/量化/引擎/参数/模板/上下文/硬件/驱动/批/调度/KV/前缀缓存/采样/输入输出长度分布/并发/到达/突发/超时/取消/数据/种子/预热/监控；记录环境/版本/测量口径/脚本/结果，否则不可比较。

**Q2：怎样设计 TTFT/TPOT/吞吐/显存压测场景？**
回答要点：基线单请求/固定长度→并发阶梯/固定 QPS/突发/长输入/长输出/混合长度/取消/多轮/前缀命中；测 TTFT/TPOT/ITL/端到端 p50/p95/p99、吞吐、KV/显存/GPU/CPU/网络/队列/失败/成本；冷/热/预热/缓存分别。

**Q3：为什么压测要报告分布和尾延迟而不是平均值？**
回答要点：排队/批/调度/长请求/冷启动/GC/网络/缓存导致长尾；平均值掩盖 p99/慢请求/公平/超时/故障；SLO 常按分位/窗口。需按长度/并发/模型/租户/阶段/时间报告分布/直方/尾/失败率。

**Q4：TTFT 和 TPOT 在压测中怎样测才准？**
回答要点：定义起止（收到请求/排队/首 token/可见文本/流事件）与时间源/采样/客户端/服务端；流式/分块/prefill/首 token 采样；长度/并发/缓存；区分排队/计算/网络；记录每请求 trace/时间戳/时钟同步/统计。

**Q5：压测显存时要注意哪些口径？**
回答要点：GPU 总显存/权重/KV/激活/临时/缓存/已分配/保留/峰值/碎片/多进程/共享/offload/KV 预留；区分请求/并发/长度/输出/模型/批/预热/释放/泄漏；OOM/降显存行为；基线/重复/长跑/对比。

**Q6：吞吐（tokens/s、请求/s）与并发/QPS 怎样换算/解释？**
回答要点：tokens/s=输入+输出 token/时间或输出 token/时间，需说明口径；请求/s 受长度/输出影响；并发/到达/QPS/Little 定律；GPU 利用率/批/服务时间；吞吐高但延迟/成本/失败可能；报告长度/资源/上下文。

**Q7：怎样做参数调优实验（max_num_seqs、chunked prefill、GPU memory utilization 等）？**
回答要点：一次改一个/记录版本/默认；固定负载/模型/硬件/长度；测 TTFT/TPOT/吞吐/显存/KV/失败/成本/公平；考虑交互（批/KV/长度/缓存/量化/并行）；从机制假设出发/小范围扫描→验证/回归/压测/边界；不抄他人最优值。

**Q8：为什么压测结果必须可复现/可比较？**
回答要点：模型/代码/硬件/负载/缓存/参数/版本变化会改变结果；只存截图/最高分不能解释/复现/回归。需脚本/配置/种子/原始数据/环境/日期/统计/失败样本/日志；同条件重复/不同日/不同 GPU 对照。

**Q9：怎样用压测定位瓶颈而不是只看数字？**
回答要点：按阶段/profile/trace/KV/GPU/CPU/网络/队列/批/显存分析；看瓶颈随并发/长度/模型/参数变化；对照单请求/无批/无前缀/不同 kernel/并行；理论估算+实验；避免把排队/客户端/网络误当引擎 kernel。

**Q10：最小压测框架的输出/验收应包含什么？**
回答要点：场景/配置/环境/版本、每请求/聚合分布/尾/成功/错误/超时/取消、资源/显存/KV/吞吐/成本、日志/trace/原始数据、瓶颈/假设/下一步/回滚、复现步骤/边界/未验证。不要只报最高 tokens/s。
