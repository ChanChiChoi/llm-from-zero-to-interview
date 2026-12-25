# 第 12 章：实现请求队列和简单 scheduler

假设推理服务里现在有三条请求：A、B 已经开始生成，C 刚刚到达。A 每轮输入一个 token，B 也每轮输入一个 token；与此同时，C 还要先处理自己的整段 prompt。Engine 每轮要回答几个实际问题：谁先用 GPU、C 什么时候准入、A 结束后能不能立刻释放它占用的行，以及这轮产生的 token 应该发回给谁。

前两章已经能处理一批 prompt，也能让固定 batch 逐 token decode。本章把它们接成请求调度循环：请求先进入 waiting queue，scheduler 根据本轮预算选出要继续 decode 的 group 和要做 prefill 的请求，模型执行后更新请求状态，再通知完成请求并回收不再使用的 cache group。

本章用 A、B、C 的请求生命周期做贯穿支架。简单版本会保留每次 prefill 形成的 decode group，不把新请求的 cache 强行拼进旧 group。这样能把队列决策、请求行和 cache 行的对应关系讲清楚；它还不是生产级 continuous batching。

## 12.0 本讲范围与资料

本章实现一个同步、单设备的教学版队列和 scheduler，假设请求已经完成输入校验和 tokenization，prompt 是非空 token ID 列表。代码沿用第十章的左 padding prefill、第十一章的 `RequestState`、`ModelWrapper.decode_one` 和 `BatchedDecodeState`，以及第八章的 `sample_next_token`。把第十、十一章的 wrapper 合并使用时，它需要同时提供 `batched_prefill` 和 `decode_one` 两个方法。

本章要把 waiting、prefill、decode、finished 这些状态沿一次请求讲完整，并用 `max_running_requests` 和 `max_batched_tokens` 控制教学 scheduler 的准入。这里的预算是帮助比较工作量的粗略代理：prefill 按左填充后的矩形张量位置数计，固定 decode group 按整组行数计。它不是 GPU 显存保证、精确 FLOPs，也不是所有推理框架统一的计量方式。

本章不实现失败隔离、取消、超时、长 prompt 分块、KV block allocator、抢占恢复、prefix cache、多 worker 调度、租户配额和 streaming backpressure。文中代码为静态审阅，未运行，也未用模型或压测验证；目标模型是否接受相同 cache、mask 和位置参数，仍要按实际模型与库版本确认。

资料方面，Orca 论文将请求级调度改为每轮迭代作出执行决策，解释了为什么生成服务不必等整批请求全部结束才调整 batch。[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)。vLLM 当前架构文档展示了一个具体生产实现：scheduler 每轮在 waiting 与 running 请求之间分配 token budget，并协调 KV cache；这只是 vLLM 当前实现，不是所有引擎都必须照搬的接口。[vLLM V1 架构说明](https://docs.vllm.ai/en/stable/design/arch_overview/)；[vLLM scheduler 配置](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)。关于如何沿用户请求追踪 tokenization、排队、prefill、decode 和首次输出，可以参考 LLM/VLM 课程的请求生命周期讲义；它用于组织讲解，版本行为仍以原始论文和框架文档为准。[The serving stack and the life of a request](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-the-life-of.html)

## 12.1 为什么需要 scheduler

如果 engine 一次取出几条请求，等其中最长的一条生成完才处理下一批，较早结束的请求会占着 batch 行，新到请求也只能排队。请求输出长度不同，这种“整批一起开始、整批一起结束”的做法会把短请求绑在长请求后面。

Scheduler 把决策点放到模型执行的迭代之间：已经开始的请求可以继续生成，新请求可以在资源允许时进入，完成的请求也可以退出。Orca 把这种粒度称为 iteration-level scheduling。它回答的是“这一次模型迭代处理哪些工作”，而不是“启动一个 batch 后等它整体跑完”。[Orca 论文摘要](https://www.usenix.org/conference/osdi22/presentation/yu)

先看对象之间的关系：

```text
新请求
  -> RequestQueue（等待准入）
  -> SimpleScheduler（本轮选哪些工作）
       ├─ 既有 DecodeGroup：继续生成一个 token
       └─ waiting 请求：组成一个 prefill batch
  -> MiniEngine 调模型并更新 RequestState
  -> 完成请求返回调用方；整组结束后丢弃该 group 的 cache 引用
```

这一版每轮可先 decode 若干既有 group，再 prefill 一批新请求；它们是两次模型 forward，不是把两类 token 拼成一次 forward。这个顺序让例子简单，也让 decode 有优先机会。生产引擎可能在同一轮把 prefill 与 decode 工作统一编排，甚至将长 prompt 分块，本章的两次 forward 不代表通用引擎结构。

## 12.2 最小状态集合

沿用 A、B、C 追踪状态时，先分清请求状态和 cache group：

| 对象 | 需要记住什么 | 例子 |
| --- | --- | --- |
| `RequestState` | 请求 ID、prompt token IDs、已生成输出、停止条件、当前阶段和时间点 | A 的 prompt 长度、已输出 token 数、是否碰到 EOS |
| `RequestQueue` | 尚未开始 prefill 的请求顺序 | C 排在队首，尚未使用模型 cache |
| `DecodeGroup` | 一次 prefill 产生的固定行顺序、共享 cache、attention mask 和下一次 cache 写入位置 | A、B 共用一个两行 cache group |
| `SimpleScheduler` | 每轮选中的 decode group、prefill 请求和剩余预算 | 本轮给 A/B 一步 decode，再准入 C |

本章请求状态采用 `WAITING`、`PREFILLING`、`RUNNING`、`FINISHED`。`WAITING` 表示还没开始 prompt forward；`PREFILLING` 表示当前已选中、正在做 prompt forward；`RUNNING` 表示已有首 token，接下来仍要 decode；`FINISHED` 表示达到 EOS 或输出上限。`DecodeGroup` 是另一层状态：只要组内还有一个请求未完成，固定行就保留在组里。

生产系统还要处理 `FAILED`、`CANCELLED`、`TIMEOUT`、`PREEMPTED` 等结束或暂停原因。本章先不模拟这些分支，但真实服务不能把它们都当作正常的 EOS 完成；否则很难判断请求为何停止，也容易泄漏资源。

## 12.3 调度指标公式

在谈公式前，先约定计时点。对请求 $i$，`a_i` 是它进入本章 waiting queue 的时间，`p_i` 是模型开始处理它的 prompt 的时间，`f_i` 是 prefill 采样完成、首 token 在 engine 内可用的时间，`e_i` 是请求在 engine 内生成结束的时间。都用单调时钟测量，不用系统日历时间相减。

这几个时间点可以分别回答“排队多久”“首 token 等了多久”“模型 prefill 花多久”“整条生成在 engine 内花多久”：

```math
W_{queue,i} = p_i - a_i
```

```math
TTFT_{engine,i} = f_i - a_i
```

```math
T_{prefill,i} = f_i - p_i
```

```math
T_{complete,i} = e_i - a_i
```

这里的 `TTFT_engine` 包含排队和 prefill，但不包含 HTTP 网络、文本反解码以及 token 发到客户端后的传输时间。线上报表如果把计时点设在客户端收到首个文本片段，就必须把网络和 API 层也纳入，并明确测量口径。不同系统报告“queue time”时也可能包含不同阶段，比较前先对齐定义。

例如，假设 A 在 queue 中等待 20 ms，开始 prefill 后 11 ms 产生首 token，之后整条生成在 engine 内 81 ms 完成。这些只是教学算术值，不是性能测量：排队时间是 20 ms，engine TTFT 是 31 ms，prefill 段是 11 ms，engine 完成时间是 81 ms。把等待和模型执行分开，才能判断是容量不够、长 prompt 太多，还是模型 forward 本身慢。

Python 里用 `time.monotonic()` 记录这些差值；系统时钟可能校时或跳变，不适合算耗时。实际线上分析还会看分位数和请求分布，不能只看一个平均值掩盖少数长时间排队的请求。

## 12.4 RequestState 扩展

第十一章的 `RequestState` 已经保存 prompt、输出 token、采样参数、随机数生成器和停止条件。本章再加入 scheduler 要用的状态与时间戳。下面是将两章接口合并后的教学版本；`append_token` 仍然把 prefill 产生的首 token 计入 `max_new_tokens`。

```python
import time


class RequestState:
    def __init__(
        self,
        request_id,
        prompt_ids,
        max_new_tokens,
        sampling_params=None,
        generator=None,
    ):
        if not prompt_ids:
            raise ValueError("prompt_ids 不能为空")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能小于 0")

        self.request_id = request_id
        self.prompt_ids = list(prompt_ids)
        self.prompt_len = len(self.prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.sampling_params = sampling_params or {}
        self.generator = generator

        self.output_ids = []
        self.next_token_id = None
        self.finished = max_new_tokens == 0
        self.finish_reason = "length" if self.finished else None
        self.status = "FINISHED" if self.finished else "WAITING"

        self.arrival_at = None
        self.prefill_started_at = None
        self.first_token_at = None
        self.finished_at = None

    def append_token(self, token_id, eos_token_id):
        if self.finished:
            raise ValueError("不能向已结束请求追加 token")

        token_id = int(token_id)
        self.output_ids.append(token_id)
        self.next_token_id = token_id

        if eos_token_id is not None and token_id == eos_token_id:
            self.finished = True
            self.finish_reason = "stop"
        elif len(self.output_ids) >= self.max_new_tokens:
            self.finished = True
            self.finish_reason = "length"

        if self.finished:
            self.status = "FINISHED"
            self.finished_at = time.monotonic()
        else:
            self.status = "RUNNING"
```

`arrival_at` 在请求进入 queue 时写入；`prefill_started_at` 在批量模型 forward 前写入；`first_token_at` 在采样完成后写入；`finished_at` 在达到结束条件时写入。这里把 `prompt_ids` 当成已 tokenization 的输入，因此 `arrival_at` 不包含 HTTP 接入和 tokenizer 耗时。要把指标用于线上比较，服务必须固定这些计时点。

## 12.5 RequestQueue

最小队列用 FIFO，也就是先进入的请求先被检查。Scheduler 需要先查看一段队首请求，再决定它们能否一起进本轮；所以队列提供 `peek_many`，预算通过后再一次性 `pop_many`。这样不会因为试算容量而误删没能准入的请求。

```python
from collections import deque


class RequestQueue:
    def __init__(self):
        self._items = deque()

    def push(self, request):
        self._items.append(request)

    def peek_many(self, limit):
        if limit <= 0:
            return []
        return list(self._items)[:limit]

    def pop_many(self, count):
        if count < 0 or count > len(self._items):
            raise ValueError("count 超出队列长度")
        return [self._items.popleft() for _ in range(count)]

    def __len__(self):
        return len(self._items)
```

FIFO 容易解释，也可能产生队首阻塞：队首长 prompt 放不进本轮剩余预算时，后面的短 prompt 即使放得下也不会越过它。按长度分桶、优先级、deadline 和 aging 都能改变这个行为，但会引入公平性、尾延迟和实现复杂度问题，本章不把它们混进最小队列。

## 12.6 Scheduler 的输入和输出

Scheduler 不直接跑模型。它收到等待队列和已有 decode groups，返回本轮的 `decode_groups`、`prefill_requests` 以及预算估算。Engine 根据这个计划调用模型，再把输出写回请求状态。

```text
输入：waiting queue、既有 decode groups、行数上限、每轮工作预算
输出：本轮 decode groups、准入 prefill 的请求、各自估算工作量
```

本章选用 decode-first：先从已有 group 中挑出能放入预算的 decode 工作，再用剩余预算尝试准入 FIFO 队首请求。`decode_cursor` 让多个 decode group 按轮转顺序获得机会，避免列表开头的 group 每轮都先吃掉全部预算。轮转只能缓解 group 间的偏置，不承诺严格公平。

```python
class SimpleScheduler:
    def __init__(
        self,
        max_running_requests,
        max_batched_tokens,
        max_prefill_requests,
    ):
        if max_running_requests <= 0:
            raise ValueError("max_running_requests 必须大于 0")
        if max_batched_tokens <= 0:
            raise ValueError("max_batched_tokens 必须大于 0")
        if max_prefill_requests <= 0:
            raise ValueError("max_prefill_requests 必须大于 0")

        self.max_running_requests = max_running_requests
        self.max_batched_tokens = max_batched_tokens
        self.max_prefill_requests = max_prefill_requests
        self.decode_cursor = 0

    @staticmethod
    def prefill_cost(requests):
        if not requests:
            return 0
        # 本教学实现使用 dense 左填充，按矩形输入位置估算。
        return len(requests) * max(r.prompt_len for r in requests)

    def schedule(self, waiting_queue, decode_groups):
        remaining = self.max_batched_tokens
        selected_decode = []

        occupied_rows = sum(group.batch_size for group in decode_groups)
        free_rows = max(0, self.max_running_requests - occupied_rows)

        if decode_groups:
            start = self.decode_cursor % len(decode_groups)
            ordered_indices = [
                (start + offset) % len(decode_groups)
                for offset in range(len(decode_groups))
            ]
            for index in ordered_indices:
                group = decode_groups[index]
                cost = group.batch_size
                if cost <= remaining:
                    selected_decode.append(group)
                    remaining -= cost
                    self.decode_cursor = (index + 1) % len(decode_groups)

        prefill_limit = min(self.max_prefill_requests, free_rows)
        candidates = waiting_queue.peek_many(prefill_limit)
        selected_prefill = []

        for request in candidates:
            trial = selected_prefill + [request]
            if self.prefill_cost(trial) > remaining:
                # FIFO：队首放不下时，本轮不越过它检查后面的请求。
                break
            selected_prefill = trial

        waiting_queue.pop_many(len(selected_prefill))
        prefill_tokens = self.prefill_cost(selected_prefill)

        return {
            "decode_groups": selected_decode,
            "prefill_requests": selected_prefill,
            "decode_tokens": self.max_batched_tokens - remaining,
            "prefill_tokens": prefill_tokens,
        }
```

代码里的 `decode_tokens` 是组内行数之和，即使某一行已经 finished，也仍按一行计，因为固定 group 的 forward 仍会处理它。`prefill_tokens` 是左填充张量的宽度乘行数。选出的两类工作在本章会被两个 forward 先后执行；预算相加只用于限制本教学循环的工作量，不表示它们在一个融合 batch 里运行。

`submit` 入口还要拒绝无法放进单轮 prefill 的 prompt：若单条 prompt 长度已超过 `max_batched_tokens`，本章没有 chunked prefill 可以处理它，继续留在队首只会永远等待。下面的 `MiniEngine.submit` 会做这个检查。

## 12.7 为什么要同时限制 max running 和 token budget

只限制同时运行的请求数不够。同样是两条请求，一条 prompt 可能只有几十个 token，另一条可能有几千个；请求数相同，prefill 输入形状和 cache 占用却可能差很多。只限制每轮 token 工作量也不够：短请求可以让一轮 token 数看起来很小，但仍会长期占住 cache 行和请求状态。

本教学实现用两个不同的旋钮近似这两类压力：

| 限制 | 在本章中数什么 | 主要防什么 | 不能保证什么 |
| --- | --- | --- | --- |
| `max_running_requests` | 已分配给 decode groups 的固定行数，加上新 prefill 可占用的行 | group 行数无限增长、请求对象和 cache 行数失控 | 不是显存精确上限；finished 占位行仍算在内 |
| `max_batched_tokens` | 本轮 decode 行数与 prefill padding 后矩形位置数之和 | 一轮塞入过多计算工作、长 prompt 一次占满模型 | 不是实际 FLOPs、耗时或显存的保证 |

在 A/B/C 例子里，A 和 B 组成两行 group；即使 A 已经结束、但 B 仍在生成，固定 group 仍占两行。`max_running_requests` 计算的是已占的 group 行，不会因为 A 的状态刚变成 finished 就立刻减一。相反，动态 cache 和动态 batch 引擎可以逐请求管理行或 KV blocks，但需要同步调整请求映射和 cache 状态。

真实引擎还要检查 KV cache 可用 block 数、模型上下文限制、显存余量、每轮工作量和调度策略。vLLM 的当前配置文档也区分了活动序列数量、每轮 token 工作量和队列限制等不同约束；参数名和语义应按部署版本核对，不能把本章两个教学变量直接当成 vLLM 配置。[vLLM scheduler 配置文档](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)

## 12.8 Decode 优先和 Prefill 优先

当新 prompt 和正在生成的请求同时等待 GPU 时，调度顺序会直接影响用户看到的延迟。继续 decode 让已有用户更快拿到下一段输出；先做新请求 prefill，则新用户可能更快看到首 token。

| 顺序 | 用户侧倾向 | 主要风险 | 本章中的表现 |
| --- | --- | --- | --- |
| Decode-first | 先保护已有请求的 token 间隔 | 新请求可能长时间排队，prefill 饥饿 | 先从 decode groups 扣预算，再给 prefill 用余额 |
| Prefill-first | 更快启动一部分新请求 | 长 prompt 可能让已有输出停顿 | 先给 prompt forward 分配预算，decode 用剩余量 |
| 混合或分块 | 可在两类工作之间细分预算 | 需要拆分 prompt、管理更细状态并观测新指标 | 本章不实现 |

“优先”不是免费提升。长 prompt 的 prefill 可能形成很长的一次 forward；长时间只 decode 又会让 waiting queue 增长。应用要先定用户目标：交互式对话可能更关心 token 间隔，离线批处理可能更关心吞吐；SLO 也可能分别约束 TTFT 与 TPOT。然后用目标模型和实际请求分布测量，不用单个静态 batch 的结果替代服务表现。

本章 decode-first 只是一个教学策略。vLLM 当前文档描述的是统一 token-budget scheduler，并支持相应版本中的 chunked prefill 等策略；它不是简单地在两个固定阶段里永久选择一边。[vLLM 架构说明](https://docs.vllm.ai/en/stable/design/arch_overview/)；[vLLM 调优说明](https://docs.vllm.ai/en/stable/configuration/optimization/)

## 12.9 Engine 主循环

`step()` 表示一次调度迭代：scheduler 先选工作，engine 执行 decode，再执行新准入请求的 prefill，最后收集完成请求并清理已经全组结束的 cache group。新请求只有在下一次 `schedule()` 才会被考虑。

```text
submit 请求 -> waiting queue
     ↓
schedule：挑选 decode groups 与 prefill 请求
     ↓
decode 每个入选 group 一步 -> 更新输出 token 和停止状态
     ↓
prefill 新准入的一批请求 -> 记录首 token，建立新 group
     ↓
cleanup：通知刚完成的请求，丢弃全员结束的 group
     ↓
下一次 step
```

一个请求在 `step` 中可能经过的转移是：`WAITING → PREFILLING → RUNNING → FINISHED`。若 prefill 采出的首 token 就是 EOS，或者 `max_new_tokens=1`，它会从 `PREFILLING` 直接到 `FINISHED`，不进入后续 decode。完成通知与 cache group 回收是两件事：短请求可以先通知客户端，但它所在的固定 group 仍可能要为同组长请求保留行。

## 12.10 run_prefill

本章只接收已经 tokenized 的 `prompt_ids`，所以 prefill 函数负责左 padding、建立 mask、调用第十章的 `batched_prefill`，再按行采样首 token。注意 `attention_mask` 才是有效位置的依据；即使 pad token ID 与 EOS 共用，也不能靠 token ID 猜 padding。

```python
import torch


def left_pad_prompt_ids(requests, pad_token_id, device):
    batch_size = len(requests)
    padded_len = max(request.prompt_len for request in requests)
    input_ids = torch.full(
        (batch_size, padded_len),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros_like(input_ids)

    for row, request in enumerate(requests):
        prompt = torch.as_tensor(
            request.prompt_ids, dtype=torch.long, device=device
        )
        input_ids[row, -request.prompt_len :] = prompt
        attention_mask[row, -request.prompt_len :] = 1

    return input_ids, attention_mask
```

所有 prompt 真实 token 对齐到张量右端，因此 `logits[:, -1, :]` 对应每行最后一个真实 prompt token。padding 行映射仍按 `requests` 列表顺序排列；后续 `past_key_values` 的 batch 行也必须保持这个顺序。

## 12.11 decode group 的概念

每次独立 prefill 会产生自己的 batch cache。为了不在教学版里实现 cache 合并，本章把这批请求和它们的 cache 一起保存为一个 `DecodeGroup`。A、B 同批 prefill 后属于 G1；后来进入的 C 单独 prefill 后属于 G2。scheduler 可以在同一个 step 里分别调用 G1、G2 的 decode，但不把两组 cache 的行直接拼接。

```python
class DecodeGroup:
    def __init__(self, requests, decode_state, pad_token_id):
        if not requests:
            raise ValueError("DecodeGroup 不能为空")
        self.requests = list(requests)
        self.decode_state = decode_state
        self.pad_token_id = int(pad_token_id)

    @property
    def batch_size(self):
        # fixed group 保留全部行，包括已经 finished 的行。
        return len(self.requests)

    @property
    def all_finished(self):
        return all(request.finished for request in self.requests)
```

组内行号与请求 ID 的映射固定为：

```text
G1 row 0 -> req-A -> cache row 0
G1 row 1 -> req-B -> cache row 1
G2 row 0 -> req-C -> cache row 0
```

同一个 group 内的 mask、cache 和 request 列表必须按相同顺序变化。G1 与 G2 的 row 0 是两个不同 cache 中的行，不能只凭行号把它们当成同一请求。独立 group 换来易理解的 cache 所有权，也意味着模型会分开做多次 forward，无法享受把所有活跃请求合成一个 batch 的全部效率。

## 12.12 run_prefill with decode group

下面的函数把 prefill 结果接成第十一章的 `BatchedDecodeState`。`first_token_ids[i]` 必须属于 `requests[i]`；`past_key_values` 与 `attention_mask` 属于整个有序 batch。只有仍有请求要继续生成时才保留 group。

```python
import time


def sample_for_request(logits, request):
    params = request.sampling_params
    return sample_next_token(
        logits,
        temperature=params.get("temperature", 1.0),
        top_k=params.get("top_k"),
        top_p=params.get("top_p", 1.0),
        generator=request.generator,
    )


def run_prefill(
    requests,
    model_wrapper,
    eos_token_id,
    pad_token_id,
):
    if not requests:
        return None

    device = model_wrapper.device
    input_ids, attention_mask = left_pad_prompt_ids(
        requests, pad_token_id, device
    )

    for request in requests:
        request.status = "PREFILLING"

    prefill_started_at = time.monotonic()
    for request in requests:
        request.prefill_started_at = prefill_started_at

    logits, past_key_values = model_wrapper.batched_prefill(
        input_ids, attention_mask
    )
    first_token_logits = logits[:, -1, :]

    first_token_ids = []
    for row, request in enumerate(requests):
        token = sample_for_request(
            first_token_logits[row : row + 1], request
        )
        first_token_ids.append(token)

    first_token_ids = torch.cat(first_token_ids, dim=0)
    prompt_lengths = attention_mask.sum(dim=-1)
    prefill_result = {
        "request_ids": [request.request_id for request in requests],
        "prompt_lengths": prompt_lengths,
        "first_token_ids": first_token_ids,
        "past_key_values": past_key_values,
        "attention_mask": attention_mask,
    }

    for row, request in enumerate(requests):
        request.prompt_len = int(prompt_lengths[row].item())
        request.first_token_at = time.monotonic()
        request.append_token(
            first_token_ids[row, 0].item(), eos_token_id
        )

    if all(request.finished for request in requests):
        return None

    decode_state = BatchedDecodeState(prefill_result)
    return DecodeGroup(requests, decode_state, pad_token_id)
```

这里逐行调用第八章的 `sample_next_token`，所以每条请求的 temperature、top-k、top-p 和 generator 都跟自己的状态绑定。生产实现可能会按采样配置把行分组或批量处理；无论采用哪种方式，logits 行、采样参数、随机数状态与 request ID 都必须对应。`DynamicCache` 的具体构造仍封装在第十章的 `ModelWrapper.batched_prefill` 中。

本章把首 token 在 engine 中采样完成时记作 `first_token_at`。它不代表客户端已收到字节；若要测端到端 TTFT，还需把 API、反解码、发送和客户端接收纳入计时。

## 12.13 run_decode 和 cache 对齐

decode 函数每次只推进一个 group 一步。模型输入的每一行是该请求上一轮新生成的 token；对应 cache 行保存它的历史上下文。finished 行仍留在固定 batch 中，但输入 pad 占位 token，并在 mask 新增位置上写 0。

```python
def run_decode_group_one_step(
    group,
    model_wrapper,
    eos_token_id,
):
    requests = group.requests
    state = group.decode_state
    device = model_wrapper.device
    batch_size = group.batch_size

    token_ids = torch.full(
        (batch_size, 1),
        group.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    valid_rows = torch.zeros(
        (batch_size,),
        dtype=state.attention_mask.dtype,
        device=device,
    )

    active_rows = []
    for row, request in enumerate(requests):
        if request.finished:
            continue
        token_ids[row, 0] = request.next_token_id
        valid_rows[row] = 1
        active_rows.append(row)

    if not active_rows:
        return

    logits, state = model_wrapper.decode_one(
        token_ids, valid_rows, state
    )
    group.decode_state = state

    for row in active_rows:
        request = requests[row]
        next_token = sample_for_request(
            logits[row : row + 1], request
        )
        request.append_token(next_token[0, 0].item(), eos_token_id)
```

例如 G1 有 A、B 两行，A 已结束而 B 仍在生成。下一次 `decode_one` 的 `valid_rows` 是 `[0, 1]`：A 的占位 token 不作为有效历史追加，B 的真实 token 与 B 的 cache 行一起推进。新 logits 只对进入本轮时仍活跃的行采样；本轮刚采到 EOS 的请求从下一轮开始才变成占位行。

第十一章的 `ModelWrapper.decode_one` 会同步扩展 mask、使用共享 `cache_position`，并按每行有效 token 数计算 `position_ids`。所以调度器只筛选“哪些 group 本轮执行”，不能随意在 group 内删掉 A 的 request 对象、却不调用 cache 行选择接口。行号一旦错配，可能不会报 shape 错误，却会把 A 的 token 接到 B 的历史上。

## 12.14 固定 group 的 decode

固定 group 的好处是 cache 行映射不变，容易检查；代价是短请求结束后，它的行还会随同组其他请求继续经过 forward。mask 可以让占位 token 不进入有效上下文，但不保证模型 kernel 跳过这一行计算。

| 时点 | G1 row 0：A | G1 row 1：B | G1 行数与 cache |
| --- | --- | --- | --- |
| prefill 后 | RUNNING，已有首 token | RUNNING，已有首 token | 2 行，cache 有效长度按 padded batch 管理 |
| 一轮 decode 采样后 | 若 A 命中 EOS，则 FINISHED | RUNNING | 仍保留 2 行，A 下一轮使用无效占位 |
| B 也结束后 | FINISHED | FINISHED | 整个 G1 才能从 engine 的 group 列表移除 |

A 的结束通知不必等到 B 结束；通知消费者与释放整个共享 cache group 是两个不同动作。因为本章没有 cache 行压缩，group 的资源占用按两行计到 B 也完成为止。这是教学实现的资源浪费，不能解释为生产引擎必须保留已结束请求的 cache。

## 12.15 cleanup_finished

完成清理做两件事：每个完成请求只通知一次；所有请求都完成的 group 从 engine 的列表移除。某个请求即使已经从 `inflight` 中拿走，仍会留在部分活跃 group 的 `requests` 列表里，直到整组结束，以维持 cache 行映射。

```python
def cleanup_finished(engine):
    completed = []

    for request_id, request in list(engine.inflight.items()):
        if not request.finished:
            continue
        completed.append(request)
        del engine.inflight[request_id]

    engine.decode_groups = [
        group
        for group in engine.decode_groups
        if not group.all_finished
    ]
    return completed
```

丢掉最后一个 Python cache 引用不等于显存监控立刻下降：框架 allocator 可能保留可复用内存。本章也没有 block manager 可逐请求释放 KV blocks。生产实现要按自身 allocator、cache 池和异步执行语义确认何时真正可复用，不能只看 Python 对象是否从列表删除。

如果请求因超时、取消或异常退出，也必须走相应的状态更新和资源清理路径。当前代码不处理这些情况；加入它们时要避免“请求已经对客户端结束，但 cache group 或队列条目还被永久保留”。

## 12.16 最小调度循环示例

用三个请求走完一轮。设 `max_batched_tokens=12`、`max_running_requests=3`，最大 prefill 请求数为 2。A 的 prompt 长 3，B 长 5，C 长 2。所有数字都是为了手算调度过程，不是性能参数建议。

| 调度点 | waiting queue | 本轮选择 | 工作量估算 | 执行后的变化 |
| --- | --- | --- | ---: | --- |
| 第 0 轮 | A、B | prefill A+B | $2\times5=10$ | 建立 G1；A/B 各拿到首 token |
| C 到达 | C | 暂不立即插入模型 | 0 | C 进入 FIFO queue |
| 第 1 轮 | C | decode G1，再 prefill C | $2+1\times2=4$ | G1 前进一步；C 建立独立 G2 并拿到首 token |
| 第 2 轮 | 空 | decode G1、G2 | $2+1=3$ | 若 A 此时结束，A 可通知完成，但 G1 仍为 B 保留两行 |
| B 后续结束 | 空 | 移除 G1 | 下一轮不再计 G1 | G1 的 cache 引用退出 engine；G2 可继续 |

第 1 轮的两类工作分开 forward：先给 G1 输入 A/B 各自上轮 token，接着给 C 做一次独立 prefill。这样做清楚但不能把它说成一个 batch forward。新来的 C 也不能直接塞进 G1，因为 G1 cache 的 batch 维度当前只有 A、B 两行。

下面把 `MiniEngine` 的提交与一步执行串起来。未包含 HTTP、异步 worker、异常恢复或流式传输；真实服务至少还要把完成 token 发回调用方，并在断连时取消不再需要的计算。

```python
class MiniEngine:
    def __init__(
        self,
        scheduler,
        model_wrapper,
        eos_token_id,
        pad_token_id,
    ):
        self.scheduler = scheduler
        self.model_wrapper = model_wrapper
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

        self.waiting_queue = RequestQueue()
        self.decode_groups = []
        self.inflight = {}
        self.seen_request_ids = set()
        self.pending_completed = []

    def submit(self, request):
        if request.request_id in self.seen_request_ids:
            raise ValueError("request_id 在当前 engine 生命周期内不能复用")
        if request.prompt_len > self.scheduler.max_batched_tokens:
            raise ValueError(
                "prompt 超过本教学 scheduler 的单轮预算；未实现 chunked prefill"
            )

        now = time.monotonic()
        self.seen_request_ids.add(request.request_id)
        request.arrival_at = now

        if request.finished:  # max_new_tokens == 0
            request.finished_at = now
            self.pending_completed.append(request)
            return

        request.status = "WAITING"
        self.inflight[request.request_id] = request
        self.waiting_queue.push(request)

    def step(self):
        plan = self.scheduler.schedule(
            self.waiting_queue,
            self.decode_groups,
        )

        for group in plan["decode_groups"]:
            run_decode_group_one_step(
                group,
                self.model_wrapper,
                self.eos_token_id,
            )

        if plan["prefill_requests"]:
            group = run_prefill(
                plan["prefill_requests"],
                self.model_wrapper,
                self.eos_token_id,
                self.pad_token_id,
            )
            if group is not None:
                self.decode_groups.append(group)

        completed = self.pending_completed
        self.pending_completed = []
        completed.extend(cleanup_finished(self))
        return completed
```

调用方反复调用 `step()`，并把返回的已完成请求交给输出层。生产 engine 通常由后台循环驱动，不要求每个 API 客户端自己调用 `step()`。这里保留同步入口，是为了让每一轮选择、模型调用和状态变化都能逐行追踪。

## 12.17 简单 scheduler 的局限

这个 scheduler 已经会在请求级别维护 waiting queue，并在迭代边界继续 decode 或准入新请求；它仍有明显限制：

1. **固定 cache group。** 新请求另起 group，不能把 cache 行加入已有 group；同一轮有多个 group 时，模型会多次 forward。
2. **没有 KV block 账本。** 行数和 token 预算只是工作量代理，无法保证请求的真实 cache 一定放得进显存。
3. **没有 chunked prefill。** 长 prompt 必须整段准入；若单条 prompt 超过上限，本章选择明确拒绝，不能让它永久卡在队首。
4. **没有请求失败和取消。** 真实服务需在异常、超时、客户端断连时停止生成并清理队列及 cache 状态。
5. **预算不是耗时。** 两个工作量相同的 batch，因模型、kernel、长度和硬件不同，实际耗时可能不同。
6. **公平策略很弱。** decode group 轮转并不意味着 waiting 请求不会饿死；长 prompt 会造成 FIFO 队首阻塞。
7. **执行是同步的。** Python 调度、采样和 GPU forward 没有并行重叠；生产系统可能异步调度或拆分 API server、engine core 和 worker。

所以本章代码适合学习状态、接口和预算决策，不适合作为吞吐、延迟或显存安全的生产实现。引擎是否适合某个业务，需要固定模型版本、输入输出长度分布、到达流量、硬件和测量口径后实测。

## 12.18 从简单 scheduler 到 continuous batching

本章把请求决定放在每轮执行之间，这和 continuous batching 的核心思路接近：完成的请求可以退出，等待请求可以在后续迭代准入，不必等整个老 batch 完成。Orca 论文解释了这种 iteration-level 调度的动机；现代引擎则还会把 KV cache 分配、请求抢占和分块 prefill 等机制一起纳入设计。[Orca 论文](https://www.usenix.org/conference/osdi22/presentation/yu)；[vLLM V1 架构说明](https://docs.vllm.ai/en/stable/design/arch_overview/)

但“每轮能做调度”还不足以等同于生产 continuous batching。本章保留各自独立的 `DecodeGroup`，没有在一轮 forward 前把新 prefill 和已有 decode 的 token 合成同一张 batch 张量。生产引擎要在请求加入、完成、重排或抢占时，让 request ID、token 位置、KV block 映射、mask 和采样状态始终对齐。

当前 vLLM 文档把 waiting 与 running 请求放入 token-budget scheduler，并描述 KV cache 不足时的抢占与重新计算行为。这是具体版本的架构选择；不同引擎可采用不同 cache 结构和调度策略。对外回答“continuous batching 是什么”时，应说清楚调度粒度、请求如何进出、cache 怎样保持映射，而不是只说“动态 batch 更快”。[vLLM scheduler 与 KV cache 架构](https://docs.vllm.ai/en/stable/design/arch_overview/)

## 12.19 调度策略的 trade-off

实际选择策略时，要同时观察用户延迟、队列和资源。下表不是排名，而是把策略改变会影响什么列清楚：

| 策略 | 可能适合的目标 | 需要监控 | 典型代价或失效边界 |
| --- | --- | --- | --- |
| FIFO | 请求无明显优先级，先到先服务容易解释 | queue wait、队首 prompt 长度、TTFT 分位数 | 长 prompt 会挡住后面的短请求 |
| Decode-first | 已在生成的交互请求需要较稳定的 token 间隔 | TPOT、decode group 等待轮数、waiting queue 增长 | 新请求 TTFT 可能恶化甚至饥饿 |
| Prefill-first | 新请求首 token 延迟优先 | TTFT、长 prompt 占用时长、已有请求 TPOT | 长 prefill 可能让正在输出的请求停顿 |
| 按 prompt 长度分桶 | prompt 长度差异大，padding 成本明显 | 各桶排队时间、batch 大小、padding 比例 | 某些桶流量不足时 batch 变小或久等 |
| 优先级或 deadline | 请求确有业务等级或时限 | 各等级 SLO、低优先级等待分布 | 低优先级请求可能长期无服务，需要 aging 或配额 |
| Chunked prefill | 长 prompt 需要与 decode 工作交错 | TTFT、TPOT、chunk 大小、cache 使用 | 实现与调度更复杂，切块本身也有成本 |

vLLM 当前调优文档讨论了 chunked prefill 与吞吐/延迟调节，且配置和默认值随版本演进。把它作为排查入口是合理的，但不能从某个版本的设置推出“某个 token budget 总是最优”。生产调参要保留基线、请求 trace、版本和硬件信息，并一次只改变能解释的变量。[vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)

## 12.20 常见误区

1. **Scheduler 就是 FIFO 队列。** 队列只保存等待请求；scheduler 还要决定已有 decode、prefill 准入、预算、完成和资源释放。
2. **请求结束就等于 cache 行释放。** 本章固定 group 的行顺序不能单独删除；只有整组完成才丢弃 group。生产实现可以更细粒度回收，但要同步更新 cache 映射。
3. **`max_running_requests` 是显存上限。** 它在本章只是行数限制；prompt 与生成长度不同，cache 用量不同，不能代替内存账本。
4. **`max_batched_tokens` 等于实际 FLOPs 或耗时。** 本章按 padded 位置和 decode 行数估算；真实计算还受 attention、kernel、模型结构和硬件影响。
5. **Decode-first 一定最好。** 它保护既有生成，却可能让新请求 TTFT 变差；策略应由服务目标和测量决定。
6. **Prefill 和 decode 已经合成一个 batch。** 本章把它们分两次 forward，预算相加不表示执行融合。
7. **一个请求生成 EOS 后就不再消耗任何资源。** 它会从输出采样和活动状态中退出，但固定 group 仍可能保留该行，直到同组请求全部完成。
8. **队列长度小代表服务健康。** 队列时长、请求长度、拒绝数、TTFT/TPOT 分位数与 KV 使用通常需要一起看；短队列也可能伴随高拒绝率。

## 12.21 面试追问

**问：为什么 LLM 推理服务需要 scheduler？**

答：一条生成请求要经过 prefill 和多轮 decode，服务的每次模型迭代都可以重新决定执行哪些工作。没有迭代级调度，结束较早的请求可能占着静态 batch 行，新请求也可能要等整批完成。Scheduler 负责让等待、运行、完成和资源预算进入同一条状态流。

**问：为什么同时限制运行请求数和 token budget？**

答：前者限制持续占用的请求行或 cache 状态数量，后者限制单轮送进模型的工作量。短 prompt 的并发很多时，单轮 token 量可能不大但 cache 行数仍会增加；少量超长 prompt 又可能在请求数不多时占满计算预算。二者都只是教学近似，真实显存约束还要看 KV cache 分配。

**问：A 已经结束，为什么还留在 G1？**

答：G1 的 `past_key_values` 是按固定 batch 行组织的。只删 `requests[0]` 会让 B 的状态索引和 cache row 0/1 错位。当前简单方案用无效占位 mask 保留 A 的行，等 B 也结束后丢弃整个 group。若想马上回收 A 的行，必须使用 cache 支持的行选择或 block 管理接口，并同步改 request 顺序、mask 和采样状态。

**问：decode-first 能解决所有排队问题吗？**

答：不能。它让已运行请求优先推进，但若 decode group 持续占满预算，waiting prefill 可能长期等不到机会。可以用预留预算、aging、deadline、chunked prefill 或混合策略改善；要根据 TTFT、TPOT 和队列分位数验证副作用。

**问：如何判断瓶颈是在队列还是模型执行？**

答：先固定 `arrival_at`、`prefill_started_at`、`first_token_at` 和 `finished_at` 的计时点，拆开 queue wait、engine TTFT、prefill 和完成时间。再按 prompt/output 长度、并发、采样配置和请求类别分组观察分位数。否则只看总体延迟，无法判断该改准入、预算、batch 形状还是模型执行。

## 12.22 小练习

1. 设 `max_batched_tokens=10`、当前只有一个两行 decode group、`max_running_requests=4`。队首 prompt 长度为 5，下一条为 2。按本章 decode-first 和 FIFO 规则，计算本轮能否准入，以及预算剩余多少；再解释为什么第二条不能越过第一条。
2. A、B 同属一个固定 group，A 在当前 decode 轮采到 EOS，B 还要继续 3 轮。画出下一轮 A/B 的 `valid_rows`、group 行数和 cache 映射，并说明 cleanup 是否移除 G1。
3. 把 scheduler 改为 prefill-first。分别描述新请求 TTFT 与已运行请求 TPOT 可能发生什么变化，并列出验证时至少要固定的模型、请求流和指标。
4. 给 `RequestState` 增加 `CANCELLED`。说明取消发生在 WAITING、PREFILLING、RUNNING 三个阶段时分别要改哪些队列、cache 和完成通知状态。本章代码没有取消逻辑，不要只增加一个布尔字段就认为处理完成。
5. 写一段手工 trace：三条不同 prompt 长度的请求先后到达，逐轮记录 queue 顺序、decode group、padded prefill cost、decode cost、预算余量、请求状态和输出 token 数。

## 12.23 本章小结

本章把推理请求放进一条能逐轮追踪的生命周期：请求入队，scheduler 选择已有 group 的 decode 和新请求的 prefill，engine 执行模型，RequestState 更新，完成请求被通知，全组结束后才丢弃固定 group 的 cache 引用。

关键工程判断有三条：请求数上限和每轮工作预算控制的是不同压力；decode 与 prefill 的优先级改变 TTFT、TPOT 和队列等待之间的取舍；任何请求排序、结束或准入都必须保住 request ID、batch 行、mask 和 KV cache 的对应关系。

这个实现是理解调度骨架的起点，不是生产 serving engine。走向生产还要补 KV block 管理、连续 batch 合并、长 prompt 分块、优先级与公平策略、失败和取消恢复、异步执行，以及在固定请求分布和硬件上的延迟、吞吐与显存测量。

## 本章面试题

**Q1：为什么推理引擎需要请求队列和 scheduler？**
回答要点：多请求到达/长短/优先级/资源有限，直接执行导致争用/尾延迟/OOM/不公平；队列/调度决定何时准入、批、KV/显存、prefill/decode 混合、抢占/取消/顺序，平衡吞吐/延迟/公平/成本/SLO。

**Q2：简单 scheduler 和 continuous batching scheduler 的差别？**
回答要点：简单/静态可能等一批/固定 batch/请求全完成再换，短请求等待长请求/新请求插不进；continuous/iteration-level 每 step 更新活跃批、完成即移除/新请求按预算加入，提高利用率/并发但调度/KV/公平/prefix/复杂。

**Q3：FCFS、优先级、公平、抢占怎样影响服务？**
回答要点：FCFS 简单但长请求/大客户阻塞；优先级保关键但可能饥饿凡人/滥用；公平/配额/权重保护多租户；抢占回收资源（KV 重算/swap/取消）有成本/延迟/重试；需结合 SLO/负载/准入/预测/租户协议。

**Q4：Admission control 与队列/限流有什么关系？**
回答要点：准入在请求进入前按资源/KV/显存/并发/token/租户/上下文/模型判断接收/排队/拒绝；限流按速率/配额；队列等待调度；要反压/偏航/超时/公平，防止队列无限积压/KV耗尽/OOM；给清晰错误/指标。

**Q5：怎样用 KV/显存预算做调度决策？**
回答要点：估算新请求 KV/上下文/输出/块/当前空闲/预留/已用/激活/碎片；不足则排队/拒绝/等待完成/抢占/evict；abort/重算/swap/recompute 风险成本；最大并发/批/长度/上下文限制；防止 OOM/雪崩/长请求占满。

**Q6：Prefill 与 decode 在调度中怎样调优先级？**
回答要点：prefill 影响新请求 TTFT/吞吐但可能阻塞 decode 尾巴；decode 影响已有 TPOT/流式体验；可分块 prefill/chunked/优先级/额度/抢占/P-D 分离/多队列；SLO/公平/租户/长度/批/峰值；不能一律先 prefill/decode。

**Q7：取消/超时/断连/错误在队列调度中怎样处理？**
回答要点：排队/运行请求取消应从队列/批/KV/块/流/指标中移除/释放/停止生成/工具；超时/deadline/客户端断开取消/释放；避免幽灵/泄漏；已产生副作用/计费/状态记录；调度器/引擎/网关一致。

**Q8：前缀缓存/共享 KV 如何改变调度？**
回答要点：命中前缀可省 prefill/共享 KV/更快/省显存，但需 token/模型/版本/位置/权限/缓存命中/失效/隔离；调度可优先/路由到命中/共享/保留；缓存命中率与公平/负载/内存边界的交互，避免缓存污染/复用不兼容。

**Q9：调度指标和决策日志应记录什么？**
回答要点：队列长度/等待/拒绝/准入/吞吐/批/KV/显存/空闲/占用、每请求等待/prefill/decode/完成/取消/抢占/重试、调度原因/决策/策略/版本/优先级/租户；TTFT/TPOT/p95/p99/SLO/公平/成本；可回放/审计/调参。

**Q10：怎样设计/验证一个简单 scheduler？**
回答要点：明确到达/长度/优先级/资源/KV/输出/停止/取消/超时模型；选 FCFS/优先级/公平/连续批/准入；实现状态/队列/批/KV/回调/错误/指标；测试/压测负载/突发/长请求/取消/显存/泄漏/公平，比较基线与/吞吐/延迟/成本/正确性。
