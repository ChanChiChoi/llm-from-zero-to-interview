# 第 11 章：实现 batched decode

上一章把多条 prompt 一次送进模型，拿到了每条请求的首 token 和 batch cache。本章继续往前走：每轮把各请求刚生成的 token 送进模型，再为每条仍在生成的请求选一个新 token。

先沿用上一章的 A、B、C：prompt 长度分别是 3、5、2。左 padding 后，模型输入宽度是 5，prefill 建立的 cache 也有 5 列。第一个 token 已经由 prefill 的 logits 采出；下一轮要把三个首 token 放成 `[3, 1]` 输入，传入同一个 batch cache，并得到下一 token 的 logits。

## 11.0 本讲范围与资料

本章实现固定请求集合的 batched decode，不加入新请求，也不在本章实现生产 scheduler。代码沿用第九章和第十章的单设备、左 padding、Transformers v4.57.1 `DynamicCache` 教学接口。模型 forward 参数、位置编码和 cache 对象都要按目标模型与版本核对；代码块静态审阅，未运行。

Transformers v4.57.1 cache 文档要求自定义循环把历史与当前 token 的 mask 一起传入，并维护有效的 `cache_position`。同一版本的 cache 接口还提供 batch 行选择方法；vLLM 则把每轮的请求调度和 KV block 管理放在 engine scheduler 中。本章先用矩形 batch 解释状态，再标出从教学 Cache 对象迁移到引擎 cache 管理的边界。[Transformers cache 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)；[Transformers v4.57.1 cache 接口](https://huggingface.co/docs/transformers/v4.57.1/en/internal/generation_utils)；[vLLM 架构与 scheduler](https://docs.vllm.ai/en/latest/design/arch_overview/)

## 11.1 从单请求 decode 到 batched decode

单请求的一轮 decode 是：

```text
上轮新 token + 这条请求的 cache -> model forward -> logits -> sample -> 下一个 token
```

三条请求一起 decode 时，模型一次接收每行一个 token：

```text
input_ids:       [y_A1, y_B1, y_C1]   shape [3, 1]
KV Cache rows:   [cache_A, cache_B, cache_C]
logits:          [logits_A, logits_B, logits_C]  shape [3, 1, vocab]
```

`y_A1` 只能和 A 的 cache 配对，B、C 同理。batch 不只是把 token 摆成矩阵；每一行还要持续对应同一个 request state 和 cache 行。

看一次具体状态。prefill 后的 mask 是 A=`[0,0,1,1,1]`、B=`[1,1,1,1,1]`、C=`[0,0,0,1,1]`。如果三条请求都还在生成，下一轮把刚采出的 token 追加到 mask，得到三行各 6 列；模型输入只有这次新 token，但 cache 中已经有前 5 列。模型返回的 logits 用于预测第二个输出 token。

## 11.2 固定 batch 的前提

先限定问题，避免把 scheduler 和模型循环混成一团：

1. 请求都已完成 batched prefill，batch 顺序暂时固定。
2. 每条请求至少要生成 1 个 token；`max_new_tokens=0` 的请求应在 prefill 前结束，不放进本章 batch。
3. 同一轮每个活跃请求最多输入 1 个新 token。
4. 请求各自有 EOS 和 `max_new_tokens` 停止状态；已结束请求用无效占位输入留在固定行中。
5. 本章暂不让新请求加入，也不做 KV block 分配。

固定 batch 容易看懂，但 finished 请求即使被 mask，也可能继续经过模型矩阵计算。后面会比较“保留占位行”和“压缩活跃行”两种路径。

## 11.3 RequestState 需要哪些字段

一个请求至少要知道自己的 ID、prompt 长度、已生成 token、下一个待送入模型的 token、停止条件和状态。不同请求的生成长度与采样参数都可能不同。

```python
class RequestState:
    def __init__(
        self,
        request_id,
        prompt_ids,
        max_new_tokens,
        sampling_params=None,
        generator=None,
    ):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能小于 0")

        self.request_id = request_id
        self.prompt_ids = prompt_ids
        self.prompt_len = len(prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.sampling_params = sampling_params or {}
        self.generator = generator
        self.output_ids = []
        self.next_token_id = None
        self.finished = max_new_tokens == 0
        self.finish_reason = "length" if self.finished else None

    def append_token(self, token_id, eos_token_id):
        self.output_ids.append(int(token_id))
        self.next_token_id = int(token_id)

        if eos_token_id is not None and self.next_token_id == eos_token_id:
            self.finished = True
            self.finish_reason = "stop"
        elif len(self.output_ids) >= self.max_new_tokens:
            self.finished = True
            self.finish_reason = "length"
```

`output_ids` 只数新生成的 token，不含 prompt。prefill 采到的首 token 也要记入，所以它已经消耗 `max_new_tokens` 配额中的一个。这里仅示范 EOS 和长度上限；stop string、拒答标记或请求取消还需额外状态。

## 11.4 batched prefill 后的状态

第十章的返回值使用 `first_token_ids`，不是旧稿里的 `next_token_ids`。把 batch 行与 request ID 对齐后，先把这些首 token 写入请求状态：

```python
def attach_prefill_result(requests, prefill_result, eos_token_id):
    if [r.request_id for r in requests] != prefill_result["request_ids"]:
        raise ValueError("request 顺序必须与 prefill 的 batch 行顺序一致")

    for i, request in enumerate(requests):
        if request.max_new_tokens == 0:
            continue
        request.prompt_len = int(prefill_result["prompt_lengths"][i].item())
        first_token_id = prefill_result["first_token_ids"][i].item()
        request.append_token(first_token_id, eos_token_id)
```

此时如果 A 的首 token 就是 EOS，A 立即结束；B、C 仍可继续。prefill 返回的 cache 是整个 batch 的 cache，不是每个请求各自独立的一份。

下面的 batch 状态保存共享 cache、共同的 attention mask 和下一次 cache 写入位置：

```python
class BatchedDecodeState:
    def __init__(self, prefill_result):
        self.past_key_values = prefill_result["past_key_values"]
        self.attention_mask = prefill_result["attention_mask"]
        # prefill 输入有 padded_len 列，下一次 decode 写在其后。
        self.next_cache_position = self.attention_mask.shape[1]
```

## 11.5 最小 batched_decode_step

每轮输入 `token_ids` 是 `[batch, 1]`。`valid_rows` 表示这些 token 中哪些属于仍活跃的请求：活跃行为 1，finished 占位行为 0。模型的 attention mask 要覆盖旧 cache 和这轮输入。

```python
import torch


class ModelWrapper:
    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def decode_one(self, token_ids, valid_rows, state):
        token_ids = token_ids.to(self.device)
        valid_rows = valid_rows.to(self.device)

        new_attention_mask = torch.cat(
            [state.attention_mask, valid_rows[:, None]], dim=-1
        )
        position_ids = new_attention_mask.long().cumsum(dim=-1) - 1
        position_ids = position_ids[:, -1:]
        position_ids.masked_fill_(valid_rows[:, None] == 0, 1)
        cache_position = torch.tensor(
            [state.next_cache_position], dtype=torch.long, device=self.device
        )

        outputs = self.model(
            input_ids=token_ids,
            attention_mask=new_attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=state.past_key_values,
            use_cache=True,
        )
        state.past_key_values = outputs.past_key_values
        state.attention_mask = new_attention_mask
        state.next_cache_position += 1
        return outputs.logits[:, -1, :], state
```

> 代码状态：静态审阅，未运行。它延续第十章的 Transformers v4.57.1 教学接口；模型必须支持这里传入的参数。

返回的 logits 形状为 `[batch, vocab]`，每行预测对应请求的下一个 token。即使 `valid_rows[i]` 为 0，固定 batch 仍会计算第 `i` 行；这个 mask 是语义上的无效位标记，不是保证 kernel 不执行该行的开关。

## 11.6 attention_mask 和 position_ids 如何增长

cache 和位置编号容易混淆。它们描述的是两个不同的坐标：

| 项目 | A：真实 prompt 长度 3 | B：真实 prompt 长度 5 | C：真实 prompt 长度 2 |
| --- | ---: | ---: | ---: |
| prefill 张量宽度 | 5 | 5 | 5 |
| prefill 后 cache 列数 | 5 | 5 | 5 |
| 下一 token 的 `position_ids` | 3 | 5 | 2 |
| 下一 token 的共享 `cache_position` | 5 | 5 | 5 |

`position_ids` 由每行有效 token 数决定，因此不同请求不同。`cache_position` 是这次共同 batch 输入写入 cache 的列位置，所以这里所有行共用 5；再做一次 decode 就共用 6。左 padding 的空位占据 batch 张量列，但不会变成 prompt 的真实位置编号。

每次 decode 都把 `valid_rows` 作为一列追加到 `attention_mask`。活跃行追加 1；finished 行追加 0。Transformers v4.57.1 自定义 cache forward 要让 mask 覆盖历史 cache 加当前输入，并传入本次输入的 cache position。具体模型是否要求显式提供 `position_ids`，要以它的 forward 签名为准。[Cache mask 与 cache position 说明](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)

## 11.7 固定 batch decode loop

整轮循环可以按下面顺序阅读：准备上轮 token、forward 一步、只给活跃行采样、更新请求状态。若一行采到 EOS 或达到长度上限，下一轮就给它传占位 token，并把该行的新增 mask 设为 0。

```text
prefill 首 token 已记录
  -> 活跃行输入各自的 last token
  -> decode forward，cache 每行追加一列
  -> 只对活跃行的 logits 调 sampler
  -> 记录新 token，检查 EOS 和各自长度上限
  -> 下一轮继续，或结束
```

固定 batch 的完整代码见 11.13。先注意停止逻辑的单位：prefill 已生成第一个 token，所以 decode 循环只在仍需预测后续 token 时运行。

## 11.8 finished mask

如果一个 batch 有 4 条请求，最长请求还需 decode 8 轮，而其他三条很早就结束，固定 batch 仍然每轮发出 4 行输入。finished 行的 mask 为 0，能避免占位 token 被当作有效历史，但通常不能让模型自动跳过整行计算。

设 decode 共执行 $T$ 轮，原 batch 大小为 $B$，第 $t$ 轮仍活跃的请求数为 $A_t$。固定 batch 处理的行数是 $BT$；如果只处理活跃行，则行数是 $\sum_{t=1}^{T} A_t$。两者之差只是“多处理了多少行”的粗略计数，不等于 FLOPs、GPU 时间或吞吐差。

## 11.9 compact batch

压缩 batch 意味着每轮只保留未完成请求，并按相同索引选择 cache 和 mask。Transformers v4.57.1 的 `Cache` 对象提供 `batch_select_indices(indices)`，可选择 cache 的 batch 行；普通 tensor 状态也要用同一组索引选择。

```python
def compact_active_rows(requests, state, active_indices):
    if not active_indices:
        return [], state

    row_indices = torch.tensor(
        active_indices, dtype=torch.long, device=state.attention_mask.device
    )
    state.past_key_values.batch_select_indices(row_indices)
    state.attention_mask = state.attention_mask.index_select(0, row_indices)
    active_requests = [requests[i] for i in active_indices]
    return active_requests, state
```

这个方法会原地改变 cache 行，因此 `requests`、mask 和 logits 的行索引必须一起切换到新顺序。它只适用于实现了该方法的 Transformers Cache 类型；旧版 tuple cache 或其他 runtime 要使用自己的 cache 选择接口。[Transformers v4.57.1 Cache 源码](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py#L3478-L3484)

压缩可以避免 finished 行继续 forward，但每轮复制/选择 cache 行也有开销。具体是否更快取决于 active 请求比例、cache 大小和实现，不能只凭上面的行数公式下结论。

## 11.10 batch 顺序为什么重要

在任何一次 forward 前，都要能从行号还原完整映射：

```text
batch row 0 -> request_id=req-A -> past_key_values row 0
batch row 1 -> request_id=req-B -> past_key_values row 1
batch row 2 -> request_id=req-C -> past_key_values row 2
```

如果只重排 `requests`，却没有按相同顺序重排 cache，模型会把 A 的 token 接到 B 的历史上。错误可能不报 shape exception，只表现为生成突然跑题或请求内容串台。

排查日志可以至少记录 `step`、`batch_row`、`request_id`、`active`、`output_len`、mask 有效长度和 cache row 索引。日志中不要为了排错记录完整敏感 prompt；用请求 ID 和状态字段通常就能检查映射。

## 11.11 每个请求不同 max_new_tokens

停止上限必须按每条请求的输出长度单独检查，而且包含 prefill 已生成的首 token。例如 A 的 `max_new_tokens=1`，它在 prefill 后已经达到上限；B 的上限为 5，则 B 还可以继续生成 4 个 token。

不要用同一个全局循环次数代表所有请求的预算。finished 行应在本轮更新后退出 active 集合，或在固定 batch 下一轮变成 mask 为 0 的占位行。实际 API 还可能有 stop sequence、最大上下文长度和取消请求等结束条件。

## 11.12 不同 sampling params

固定 batch 中可能同时有 greedy 请求，也有 top-p 或 temperature 不同的请求。模型先给出每行 logits；之后要对每一行应用该 request 的参数，再采样。最简单的正确做法是逐活跃行调用第八章的 sampler：

```python
for row in active_rows:
    request = requests[row]
    params = request.sampling_params
    next_id = sample_next_token(
        logits[row : row + 1],
        temperature=params.get("temperature", 1.0),
        top_k=params.get("top_k"),
        top_p=params.get("top_p", 1.0),
        generator=request.generator,
    )
```

逐行处理容易验证请求参数没有串行，但 Python 循环可能不是高效实现。生产 sampler 可以把相同配置的行分组，或写批量 logits processor；要保证每行仍使用自己的配置、随机数生成器和停止策略。若请求进出 batch 后复现结果发生变化，除了模型数值路径，也要检查每请求 generator 是否随 request state 保留。

## 11.13 固定 batch decode 的完整骨架

下面把状态、占位输入和停止条件接起来。假设所有进入循环的请求已经由第十章完成 prefill，`RequestState` 已记录首 token；所有请求共用一个 sampler 设置。请求各自的 `max_new_tokens` 和 EOS 仍逐行生效。

> 代码状态：静态审阅，未运行；依赖 11.3 的 `RequestState`、11.4 的 `BatchedDecodeState`、11.5 的 wrapper 和第八章 sampler。

```python
def run_fixed_batch_decode(
    requests,
    prefill_result,
    model_wrapper,
    sampler,
    eos_token_id,
    pad_token_id,
):
    if [r.request_id for r in requests] != prefill_result["request_ids"]:
        raise ValueError("requests 顺序必须与 prefill batch 一致")

    state = BatchedDecodeState(prefill_result)
    batch_size = len(requests)
    device = model_wrapper.device
    token_ids = torch.full(
        (batch_size, 1), pad_token_id, dtype=torch.long, device=device
    )
    valid_rows = torch.tensor(
        [not r.finished for r in requests],
        dtype=state.attention_mask.dtype,
        device=device,
    )
    for row, request in enumerate(requests):
        if not request.finished:
            token_ids[row, 0] = request.next_token_id

    while any(not r.finished for r in requests):
        logits, state = model_wrapper.decode_one(token_ids, valid_rows, state)
        active_rows = [
            row for row, request in enumerate(requests) if not request.finished
        ]
        row_indices = torch.tensor(active_rows, dtype=torch.long, device=device)
        active_logits = logits.index_select(0, row_indices)
        active_next_ids = sampler.sample(active_logits)

        token_ids = torch.full(
            (batch_size, 1), pad_token_id, dtype=torch.long, device=device
        )
        token_ids.index_copy_(0, row_indices, active_next_ids)

        for local_row, batch_row in enumerate(active_rows):
            requests[batch_row].append_token(
                active_next_ids[local_row, 0].item(), eos_token_id
            )

        valid_rows = torch.tensor(
            [not r.finished for r in requests],
            dtype=state.attention_mask.dtype,
            device=device,
        )

    return requests, state
```

如果三个请求的首 token 都有效，第一次调用 decode 输入的是 `[3,1]`，这次 forward 预测各自的第二个 token。若 A 已在 prefill 后结束，A 行从第一次 decode 起就使用 pad 占位、mask 为 0，也不会送入 sampler。若所有请求都结束，循环不会再调用模型。

## 11.14 更接近 engine 的循环

生产引擎不会长期保留一组固定行。每轮 scheduler 会根据运行状态和可用 KV 空间，决定哪些请求继续执行、哪些请求结束、是否加入新请求。cache 的映射常由 block table 或类似结构维护，而不是 Python 里整块复制 `past_key_values`。

当前 vLLM 架构文档描述 scheduler 在每个 iteration 为 waiting 和 running 请求分配 token budget，并协调 KV cache；其状态和调度策略比本章单设备 DynamicCache 复杂得多。[vLLM scheduler 架构](https://docs.vllm.ai/en/latest/design/arch_overview/)

## 11.15 batched decode 和 continuous batching 的区别

本章的固定 batched decode 是：一批请求已就位，按同一行顺序一起 decode；finished 行占位或在显式压缩时移除。

Continuous batching 则在模型的连续迭代之间更新活动请求集合：完成的请求可以退出，等待中的请求可以在资源允许时进入。它需要 scheduler、KV cache 分配与回收、准入和队列策略。具体引擎可能在同一 iteration 混合 prompt prefill token 与 decode token，不能把 serving engine 简化成“每轮只有一个固定 decode batch”。

## 11.16 常见 bug

1. **请求和 cache 行对不上。** 先打印 `batch_row -> request_id -> cache row`；检查任何排序和筛选是否同步作用到 cache。
2. **attention mask 长度没增长。** 每轮输入一个 token 后，mask 最后一维应增加 1；Transformers 自定义 cache forward 的 mask 要覆盖 past 和 current。
3. **把 `cache_position` 当成每请求的 `position_ids`。** 在本章的 padded batch 中，cache 写入列位置共用；真实位置 ID 按每行有效 token 数递增。
4. **finished 后仍追加输出。** 生成 EOS 或达到长度上限后，先更新 request 状态，再让下一轮将其标成 inactive。
5. **结束请求的占位输入仍标为有效。** pad 占位行应在新增 mask 中写 0，不能让它进入后续上下文。
6. **短请求上限提前一个 token。** 检查 prefill 的首 token 是否已经计入 `max_new_tokens`。
7. **压缩请求后只改 requests 列表。** Cache、mask、position 状态和采样参数都必须按同一 active indices 重新对齐。

## 11.17 常见误区

1. **batched decode 只是把最新 token 拼成 tensor。** 还要维护 cache、mask、位置、停止条件和行映射。
2. **mask 为 0 就代表这一行不消耗计算。** 它表示输入无效；固定 batch 的 forward 通常仍包含该行。
3. **每个请求都使用同一个 `max_new_tokens`。** 输出预算按请求独立维护，并计入 prefill 后已生成的首 token。
4. **cache 可以直接按旧 tuple 格式切。** Transformers 新版 cache 是对象并提供相应选择方法；其他版本或 runtime 的处理接口不同。
5. **固定 batch decode 就是 continuous batching。** 固定 batch 不会动态接纳新请求，仍缺 scheduler 和资源管理。
6. **移除 finished 行一定更快。** Cache 选择/复制有成本，要在目标 batch 和 cache 大小下比较实际延迟与吞吐。

## 11.18 面试追问

面试官问“batched prefill 和 batched decode 的输入有什么不同”，先说 prefill 每行输入完整 prompt，decode 每行通常只输入上轮新生成的一个 token；两者都需要按行维护 request 与 KV cache 的对应关系。

若追问“不同长度请求的 position 怎么办”，以 A/B/C 的 3、5、2 token 为例：左 padding 后 cache 物理列宽都是 5，下一次 decode 的 cache 写入位置都是 5；但三个请求的 `position_ids` 分别从 3、5、2 开始。mask 每轮按活跃状态追加 1 或 0。

若问“一个请求结束后怎么处理”，可以先保留固定行、将后续占位输入 mask 为 0，代码简单但还付出 forward 行开销；也可以 compact batch，按同一索引选择 cache 和 mask，但会增加状态搬动成本。生产引擎通常用 scheduler 与 KV block manager 动态更新活动集合。

若输出突然串台，优先检查 request ID、batch row、cache row 的映射，再检查 mask 长度、cache position、position IDs 和输出回写；不要一开始只比较最终文本。

## 11.19 小练习

1. 对 prompt 长度 3、5、2 的 A/B/C，列出 prefill 后 mask、下一轮输入 token、position IDs 和 cache position。
2. 让 A 的 prefill 首 token 为 EOS，手工写出固定 batch 第一次 decode 的 `token_ids` 和 `valid_rows`。
3. 给 A/B/C 设置不同的 `max_new_tokens`，追踪 prefill 首 token 和后续 decode 如何消耗各自预算。
4. 为每轮打印 `step、request_id、active、output_len、mask 有效长度、cache row`，设计一次能发现 A/B 行交换的检查。
5. 用 Transformers v4.57.1 `DynamicCache.batch_select_indices` 设计 compact 顺序，说明 cache 和 mask 如何一起选择；不要求下载模型执行。
6. 让三条请求使用不同 temperature/top-k/top-p，比较逐行处理与按参数分组时必须保持哪些行为一致。

## 11.20 本章小结

Batched decode 每轮让多个请求各输入一个新 token，并从对应 logits 选出下一个 token。实现时要同时推进 request 状态、cache、mask、每行位置和输出；共享 cache 的 batch 行必须持续与 request ID 对齐。

固定 batch 可以保留 finished 行，用 mask 为 0 的占位输入换取代码简单；compact batch 可以少算无效行，但要同步选择 cache、mask 和请求状态。两者都还不是完整 serving 调度。下一章会引入请求队列和 scheduler，处理等待中的请求何时进入模型。

## 本章面试题

**Q1：Batched decode 的核心执行循环是什么？**
回答要点：每 iteration 对所有活跃请求取上一步 token→batch 前向/读各自 KV→每请求位置/mask/KV 追加→各请求独立采样/停止→流式输出/移除完成请求→继续活跃集合；每步 shape/请求集合/长度/停止动态变化，需的状态/调度/KV/输出管理。

**Q2：Decode 为什么是 memory-bound，批怎样改善？**
回答要点：每步读权重+历史 KV、少量 token 计算，GPU 计算利用率低、显存带宽/延迟受限；批可摊薄权重读取/提高并行/吞吐，但 KV 读取随批/长度增大、显存/带宽/尾延迟上升，需平衡 batch/并发/SLO。

**Q3：Batched decode 中每个请求的 KV 和位置怎样管理？**
回答要点：每请求维护已生成长度/位置/槽位/块/停止/采样参数；每步把新 K/V 写到下一位置并 attention 读历史；padding/变长/有效长度/批变化/完成释放；共享/分页/位置/因果 mask 防串；动态移除需整理/索引/状态。

**Q4：每个请求独立停止条件在 batch 中怎样处理？**
回答要点：可能有不同 max_tokens/stop token/stop string/EOS/内容/取消/超时/错误，某请求先完成应从批移除/释放/流式结束/计数，其他继续；mask/取样/输出/预算脱离 batch；每步检查/避免 padding 继续采样/释放后仍计算。

**Q5：Batched decode 的采样怎样做到每请求不同？**
回答要点：每请求 temperature/top-k/top-p/seed/penalty/约束/stop/最大长度；对 batch logits 逐行 mask/采样/归一化/处理禁止 token；向量化/避免共享随机状态；输出每请求独立/可复现；key/日志/版本；不同采样影响长度/资源/KV。

**Q6：批中请求长度不一导致 padding/浪费怎么办？**
回答要点：padding 到最大 token/位置，短请求浪费计算/mask；可 varlen/ragged/flash attention/分桶/排序/packed/cuda graph/padding 管理/动态批；平衡 kernel/显存/复杂度/尾延迟；需要正确 mask/位置/KV/输出映射。

**Q7：Batched decode 的显存/带宽瓶颈有哪些？**
回答要点：KV 读取（长度×批×层/头×精度）+权重+激活/临时/输出/logits；随上下文/输出/批/并发增长，带宽/容量/碎片/共享/收集/写 KV；大 batch 可能降延迟/增吞吐但显存/KV 满；量化/压缩/分页/offload/减少批/限流。

**Q8：Batched decode 与 prefill 混批为什么复杂？**
回答要点：prefill 多 token/大计算/建 KV，decode 少 token/读 KV/延迟敏感；混合可填充 GPU/平滑但新 prefill 阻塞 decode、长度/KV/位置/调度不同、瞬态显存/带宽、TTFT/TPOT/公平/优先级难；需 chunked prefill/P-D/调度 admission/分池。

**Q9：怎样优化 batched decode 的延迟/吞吐？**
回答要点：批/连续批/动态；KV 分页/压缩/GQA/量化/共享；kernel fusion/cuda graph/FlashDecoding/投机/并行；请求调度/优先级/长度桶；限制最大输出/上下文/并发；减少同步/CPU 开销/网络；测 TTFT/TPOT/p99/吞吐/显存/成本/质量。

**Q10：实现 batched decode 时怎样验证正确性和释放？**
回答要点：单请求 vs 多请求/不同长度/停止/采样/seed/批加入/完成/取消/异常；对比 logits/token/输出/KV/位置；检查请求移除后 KV/显存/流/指标；长时间/并发/动态批有无泄漏/串扰；版本/硬件/精度。
