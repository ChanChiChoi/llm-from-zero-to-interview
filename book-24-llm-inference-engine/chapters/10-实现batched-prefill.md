# 第 10 章：实现 batched prefill

上一章让一条请求先处理完整 prompt，再用 KV Cache 逐 token 生成。本章把入口扩展到多条请求：一次 forward 处理一批 prompt，为每行输入拿到首 token logits 和初始 cache。

先看这批请求：A 有 3 个 token，B 有 5 个，C 有 2 个。模型一次张量计算要求每行宽度一致，所以要补齐短 prompt。补齐会带来三个要一起处理的问题：模型怎样识别 padding、首 token 应该从哪个位置的 logits 预测、每行结果怎样和原请求对应。

一次处理多条请求可以提高吞吐，但不保证每个请求都更快。batch 等待、长度差异、显存和 cache 组织都会影响结果。本章先实现一个能看清这些状态的单卡教学版本。

## 10.0 本讲范围与资料

本章从 Hugging Face Transformers v4.57.1 的 tokenizer、generation 与 cache 接口展开，限定为 decoder-only 模型、单设备、无截断的文本 prompt，以及一个静态 batch 的 prefill。示例会保留每个请求的 `attention_mask`、位置和 batch 行映射；不实现动态请求加入、请求取消或生产调度。代码只做静态审阅，未在本地运行。

Transformers 的 tokenizer 可以把多条文本编码成统一长度的 tensor，并返回 padding mask；Transformers generation 的 v4.57.1 实现会在模型支持 `position_ids` 时，根据 mask 推导位置。当前 Hugging Face LLM 教程推荐 decoder-only 批量生成使用左 padding。具体模型 forward 是否接受 `position_ids`、`cache_position` 和 `DynamicCache` 的组合，仍应按目标模型与版本核对。[Transformers tokenizer 文档](https://huggingface.co/docs/transformers/v4.57.1/en/internal/tokenization_utils)；[v4.57.1 generation 源码](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py)；[LLM 批量生成与 padding 说明](https://huggingface.co/docs/transformers/main/llm_tutorial#padding-side)

## 10.1 为什么需要 batched prefill

如果 GPU 每次只处理一个 prompt，就要重复启动模型计算：

```text
请求 A -> forward
请求 B -> forward
请求 C -> forward
```

把三条请求放在同一个 batch 后，模型可以一次计算多行：

```text
[请求 A, 请求 B, 请求 C] -> 一次 forward -> 每行的 logits 与 cache
```

这能减少逐请求处理的空档，并让 GPU 同时处理更多 token。它常能提升整体吞吐；但若服务为了凑 batch 让请求排队，单条请求的首 token 延迟（TTFT）可能变长。prompt 长度相差很大时，补齐也会让张量包含大量 padding 位置。因此评估 batch 效果要同时看吞吐、TTFT、padding 和显存，不能只看 batch size。

## 10.2 最小输入示例

假设三条 prompt 经 tokenizer 后分别有 3、5、2 个 token：

```text
请求 A: [a, b, c]
请求 B: [d, e, f, g, h]
请求 C: [i, j]
```

最宽一行有 5 个位置。若左侧补齐，输入和 mask 是：

| 请求 | `input_ids` | `attention_mask` | 真实长度 |
| --- | --- | --- | ---: |
| A | `[PAD, PAD, a, b, c]` | `[0, 0, 1, 1, 1]` | 3 |
| B | `[d, e, f, g, h]` | `[1, 1, 1, 1, 1]` | 5 |
| C | `[PAD, PAD, PAD, i, j]` | `[0, 0, 0, 1, 1]` | 2 |

两类输入不能混为一谈：`input_ids` 的 padding token 用来凑齐张量形状，`attention_mask` 中的 0 告诉模型这些位置不是真实上下文。mask 是 padding 有效位标记；模型仍按自己的 causal attention 规则限制每个 token 能看见的后续位置。

## 10.3 padding_side：左 padding 还是右 padding

右 padding 会把短 prompt 的空位放在末尾：

```text
[a, b, c, PAD, PAD]  mask [1, 1, 1, 0, 0]
[d, e, f, g, h]      mask [1, 1, 1, 1, 1]
```

如果直接取 `logits[:, -1, :]`，A 取到的是 padding 位置的 logits。左 padding 把真实 token 对齐到右端：

```text
[PAD, PAD, a, b, c]  mask [0, 0, 1, 1, 1]
[d,   e,   f, g, h]  mask [1, 1, 1, 1, 1]
```

此时每行最后一列都是最后一个真实 token，取 `logits[:, -1, :]` 才能同时得到 A 和 B 的首 token logits。Hugging Face 当前 LLM 教程因此建议 decoder-only 批量生成使用左 padding；模型收到错误的右 padding 时，确实可能从 padding 位置继续生成。[Hugging Face padding side 说明](https://huggingface.co/docs/transformers/main/llm_tutorial#padding-side)

右 padding 仍可用于一次 prefill：只要 attention mask 和模型位置输入正确，并按每行真实末位置 gather logits。它适合用来理解 logits 选位；后续要接批量 decode 时，不能只改 logits 下标，还要把每行位置、cache 中的 padding 槽和下一步输入一起处理。本章主路径用左 padding，下一章再接 batched decode。

## 10.4 tokenizer 批量编码

Hugging Face tokenizer 可以一次编码多条字符串、补齐到本批最长长度，并返回 PyTorch tensor：

```python
encoded = tokenizer(
    prompts,
    return_tensors="pt",
    padding=True,
    truncation=False,
    return_attention_mask=True,
)
```

本章显式关闭截断，避免为了凑形状悄悄丢掉 prompt 尾部。请求超过模型上下文上限时，应在进入模型前按服务策略拒绝、裁剪或拆分，并记录实际 token 长度。

有些 tokenizer 没有独立的 pad token。教学示例可以在 tokenizer 已有 EOS token 时把它指定为 pad token，但这不等于 prompt 中每个 EOS 都是 padding。必须使用 tokenizer 返回的 `attention_mask`；不能简单用 `input_ids != eos_token_id` 反推 mask，否则真实 EOS 也可能被误标为 padding。[Tokenizer padding 与 mask 参数](https://huggingface.co/docs/transformers/v4.57.1/en/internal/tokenization_utils)

## 10.5 Batched TokenizerWrapper

下面的 wrapper 固定使用左 padding，并要求 tokenizer 有 pad token 或 EOS token。它返回 tokenizer 产生的真实 mask，不从 token ID 猜哪些位置是 padding。

> 代码状态：静态审阅，未运行；依赖 Transformers tokenizer 的标准批量接口。

```python
class TokenizerWrapper:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is None:
                raise ValueError("tokenizer 必须提供 pad token 或 eos token")
            tokenizer.pad_token = tokenizer.eos_token

        tokenizer.padding_side = "left"

    def encode_batch(self, prompts):
        if not prompts:
            raise ValueError("prompts 不能为空")

        return self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            return_attention_mask=True,
        )
```

返回的 `input_ids` 和 `attention_mask` 都是 `[batch_size, padded_len]`。如果 pad token 与 EOS token 共用一个 ID，mask 仍能区分“真实 EOS”和“补齐位置”。

## 10.6 修改 ModelWrapper 支持 attention_mask

第九章的单请求 wrapper 处理一行输入。本章把 `input_ids` 和 mask 一起交给模型，并按 mask 计算每行的 `position_ids`。cache 位置则按本次输入张量的列位置生成；位置编码的含义与 cache 存放槽位的含义不同。

下面限定为 Transformers v4.57.1 中支持这些参数的 decoder-only 模型和单设备模型。实际模型若采用不同 Cache API 或位置编码，应按它的 forward 契约调整，不要把教学 wrapper 当成所有模型的通用适配器。

> 代码状态：静态审阅，未运行。它延续第九章 `DynamicCache` 教学路径，不承诺对任意 Transformers 模型直接可运行。

```python
import torch
from transformers import DynamicCache


class ModelWrapper:
    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def batched_prefill(self, input_ids, attention_mask):
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        _, seq_len = input_ids.shape
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask 和 input_ids 形状必须相同")
        if torch.any(attention_mask.sum(dim=-1) == 0):
            raise ValueError("每个请求至少要有一个有效 token")

        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        cache_position = torch.arange(
            seq_len, dtype=torch.long, device=self.device
        )
        past_key_values = DynamicCache(config=self.model.config)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return outputs.logits, outputs.past_key_values
```

Transformers v4.57.1 的 generation 准备逻辑会根据 `attention_mask` 累积出位置编号，并把 padding 位置的 `position_ids` 填为一个安全值；示例按这个机制解释左 padding。不是每个模型都在 `forward` 暴露相同参数，所以最终应以目标模型签名为准。[v4.57.1 generation position IDs 实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L3180-L3192)

## 10.7 实现 batched_prefill

有了 tokenizer 和模型 wrapper 后，一次 prefill 的顺序是：批量编码、模型 forward、从每行拿到首 token logits、按行采样。左 padding 让最后真实 token 都在最右列：

```python
def batched_prefill(tokenizer_wrapper, model_wrapper, sampler, prompts):
    encoded = tokenizer_wrapper.encode_batch(prompts)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    all_logits, past_key_values = model_wrapper.batched_prefill(
        input_ids, attention_mask
    )
    first_token_logits = all_logits[:, -1, :]
    first_token_ids = sampler.sample(first_token_logits)

    return {
        "input_ids": input_ids.to(model_wrapper.device),
        "attention_mask": attention_mask.to(model_wrapper.device),
        "first_token_logits": first_token_logits,
        "first_token_ids": first_token_ids,
        "past_key_values": past_key_values,
    }
```

如果输入 batch 是上节的 A、B、C，`first_token_logits` 的形状是 `[3, vocab_size]`，第 0、1、2 行分别属于 A、B、C。sampler 对每行单独选 token，返回形状 `[3, 1]` 的 token IDs。行号与请求的映射必须保持一致。

## 10.8 右 padding 下如何取最后真实位置

如果改用右 padding，短序列的最后真实位置不一定在 `seq_len - 1`。对“只有左 padding 或只有右 padding、每行至少一个有效 token”的简单 batch，可以从 mask 找到每行最后一个 1 的位置：

```python
def gather_last_token_logits(logits, attention_mask):
    # logits: [batch, seq_len, vocab]
    # attention_mask: [batch, seq_len]，每行至少一个有效 token。
    batch_size, seq_len, _ = logits.shape
    positions = torch.arange(seq_len, device=logits.device)
    last_indices = (
        attention_mask.to(torch.long) * positions.unsqueeze(0)
    ).amax(dim=-1)
    batch_indices = torch.arange(batch_size, device=logits.device)
    return logits[batch_indices, last_indices, :]
```

右 padding 的 A mask 是 `[1, 1, 1, 0, 0]`，函数会取下标 2；左 padding 的 A mask 是 `[0, 0, 1, 1, 1]`，会取下标 4。这样即使改了 padding 方向，也不会把 padding 位置当作首 token 的预测位置。若一行全是 padding、mask 中间有洞，或混用多模态块 mask，这个简化函数不适用。

## 10.9 Sampler 兼容 batch

第八章的 sampler 输入是 `[batch, vocab]`，本章先通过最后位置选择把模型的 `[batch, seq_len, vocab]` logits 变成这个形状，所以不需要让 sampler 同时猜测两个接口：

```python
next_token_ids = sampler.sample(first_token_logits)
```

若把右 padding 输入时产生的完整三维 `logits` 直接交给只取 `logits[:, -1, :]` 的 sampler，短 prompt 会在 padding 位置采样。请求之间还可能有不同的 temperature、top-k 或停止规则；本章假设使用同一 sampler 配置，按请求传不同参数要由 sampler 显式接收每一行的配置，不能依赖 batch 行顺序暗中对齐。

## 10.10 生成每个请求的首 token

`first_token_ids` 中每一行对应一个 prompt。假设 batch 行映射为 `[req-A, req-B, req-C]`，那返回的第 0 行 token 就只能追加到 `req-A`，不能因为请求完成顺序变化而按新的列表位置猜归属。

采到 EOS 的请求可以立即标记结束，不必进入下一轮 decode。其他请求把新 token 作为之后 batched decode 的输入。即使 token 一样，也要按请求记录，因为每条请求有自己的 prompt、输出、停止状态和 cache 行。

## 10.11 Request 对象如何保存 prefill 结果

每个请求保存自身状态；整个 batch 的 cache 则由这批请求共同持有。教学对象可以这样分开：

```python
class RequestState:
    def __init__(self, request_id, prompt_ids):
        self.request_id = request_id
        self.prompt_ids = prompt_ids
        self.prompt_len = len(prompt_ids)
        self.output_ids = []
        self.finished = False


class PrefillBatchState:
    def __init__(self, requests, attention_mask, past_key_values):
        self.requests = list(requests)  # 顺序就是 cache 的 batch 行顺序
        self.attention_mask = attention_mask
        self.past_key_values = past_key_values
```

收到 `[B, 1]` 的首 token IDs 后，按同一行索引更新 `requests[i].output_ids`。不能把一整个 batch cache 随意写进每个 request 对象，声称它们各自拥有独立 cache；本章的 cache 是共享 batch 维度张量，后续要拆行、重排或移除请求时，必须同步调整所有层的 cache 和请求映射。生产引擎通常会用 cache block 句柄和调度状态表达这种关系。

## 10.12 past_key_values 的 batch 维度

概念上，某一层的 cache 常可理解为：

```text
key/value: [batch, num_kv_heads, cached_len, head_dim]
```

具体模型可能交换维度、使用专门的 `Cache` 对象，或者采用滑动窗口、混合 attention 等布局，不能把这个概念形状当作通用 API。对于本章左 padding 的 dense batch，cache 的 token 维度按统一张量长度增长，短请求也占有 pad 槽；attention mask 负责让模型不把这些 pad key 当作真实上下文。

因此，cache 的行数和请求顺序是一一对应的，token 维度的最大长度不代表每条请求都有同样多的有效 prompt token。动态增删行、处理每请求有效长度和释放 cache 都是后续批量 decode 与 serving 调度要解决的问题。[Transformers cache 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)

## 10.13 padding 带来的浪费

一批 prompt 的长度是 $L_1, L_2, \ldots, L_B$，补齐到最长长度 $L_{\max}$ 后，输入张量包含 $B L_{\max}$ 个位置；真实输入一共只有 $\sum_i L_i$ 个 token。可以用下面的比例衡量“输入位置中有多少是 padding”：

```math
R_{\mathrm{pad}} = \frac{B L_{\max} - \sum_i L_i}{B L_{\max}}
```

例如 prompt 长度为 $10,20,30,4000$，补齐后的张量有 $4\times4000=16000$ 个位置，真实 token 一共 $4060$ 个，输入位置 padding 比例约为 $74.6\%$。短 prompt 本身没有变长，但它们在这个矩形张量里占了大量空位。

这个比例只数输入位置，不等于精确 FLOPs 或耗时比例。dense attention 的开销还与 query/key 位置组合有关，具体 kernel 是否跳过无效位置也会改变实际浪费。它适合快速判断长度差异是否值得处理，不代替目标模型上的性能测量。

按 prompt 长度分桶能减少不同长度被迫对齐的情况，但桶太窄会让请求等待更久、batch 变小；桶太宽会保留较多 padding。工程上要根据请求长度分布和延迟目标调节，不存在对所有服务都最佳的桶宽。

## 10.14 长 prompt、token budget 和 chunked prefill

假设一轮计划最多处理 512 个真实 prompt token。队列里有长度 400 和 300 的请求时，二者不能同时完整放进这轮预算；scheduler 可以先选一个，或者根据系统策略将长 prompt 拆成多个 chunk。这个 512 只是举例，实际预算由模型、硬件和 runtime 配置决定。

vLLM 当前 scheduler 文档把 `max_num_batched_tokens` 描述为单轮可处理 token 的上限，并允许在启用 chunked prefill 后按剩余预算切分 prefill 请求。这是具体引擎的调度参数，不是所有框架共同使用的配置名。[vLLM scheduler 文档](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)

基础 batched prefill 是“把若干完整 prompt padding 后一起 forward”；chunked prefill 则把较长 prompt 分轮处理，并需要在请求状态中继续保存已处理位置与 cache。它能把长 prefill 的工作纳入逐轮调度，但切块大小还会影响首 token 延迟、decode 插队空间和调度开销。本章不实现 chunked prefill，也不把 token budget 当作 GPU 容量保证。

## 10.15 最小完整代码骨架

下面把前面讲过的入口串起来：保持请求顺序，获得一批输入，计算每行首 token logits，并让 sampler 返回同一顺序的首 token。它依赖本章前面定义的 wrapper 和第八章 sampler；不含请求队列、错误隔离或后续 decode。

> 代码状态：静态审阅，未运行。适用于本章限定的单设备、静态 batch 和兼容 v4.57.1 cache 参数的 decoder-only 模型。

```python
def run_batched_prefill(
    request_ids, prompts, tokenizer_wrapper, model_wrapper, sampler
):
    if len(request_ids) != len(prompts):
        raise ValueError("request_ids 与 prompts 必须按行一一对应")

    encoded = tokenizer_wrapper.encode_batch(prompts)
    input_ids = encoded["input_ids"].to(model_wrapper.device)
    attention_mask = encoded["attention_mask"].to(model_wrapper.device)

    all_logits, past_key_values = model_wrapper.batched_prefill(
        input_ids, attention_mask
    )
    # 本章主路径用左 padding，因此每行最后真实 token 都在最后一列。
    first_token_logits = all_logits[:, -1, :]
    first_token_ids = sampler.sample(first_token_logits)

    return {
        "request_ids": list(request_ids),
        "prompt_lengths": attention_mask.sum(dim=-1),
        "first_token_ids": first_token_ids,
        "past_key_values": past_key_values,
        "attention_mask": attention_mask,
    }
```

返回值中，`request_ids[i]`、`prompt_lengths[i]` 和 `first_token_ids[i]` 始终属于同一条请求；`past_key_values` 与 mask 属于整个有序 batch。把请求排序或删除某一行时，要一并改变 cache 中对应行，不能只改 ID 列表。

## 10.16 和生产 engine 的差距

这个版本回答的是“如何把一组 prompt 正确地放进一次 forward”。生产 engine 还要处理请求在计算过程中加入或结束、长度分桶、超长 prompt 切块、KV block 分配、请求取消、显存预算和不同请求的采样参数。

真正衡量改动效果时，至少要固定模型版本、硬件、请求长度分布和到达方式；同时记录吞吐、TTFT、显存、队列等待和 padding 指标。单纯把 batch size 调大，可能让吞吐提高，也可能因排队、长 prompt 和 cache 占用使交互延迟变差。本章没有运行模型或压测，因此不提供性能收益数字。

## 10.17 常见误区

1. **batch 只是把 prompts 放进一个 list。** 模型 forward 需要统一形状的 tensor；还要一起维护 mask、设备和请求行号。
2. **pad token ID 本身能告诉你哪些位置是 padding。** pad 可与 EOS 共用 ID；用 tokenizer 返回的 mask 区分真实 token 和补齐位置。
3. **左右 padding 都能直接取 `logits[:, -1, :]`。** 只有左 padding 能让不同长度请求的真实末 token 对齐在最后一列；右 padding 必须按 mask 找位置。
4. **`attention_mask` 处理了所有 attention 规则。** 它在本例中标记有效 token；因果可见范围由模型 causal attention 另行处理。
5. **cache 可以随便按行切片并分发给 request。** batch cache 与请求行顺序绑定；重排、删除和重入 batch 时必须同时管理每层 cache 状态。
6. **batch 越大，单请求越快。** 批处理可能提升总吞吐，却可能增加组 batch 等待、padding、显存和 TTFT。
7. **batched prefill 就是 continuous batching。** 本章一次性处理静态 batch；continuous batching 会在 decode 过程中持续改变活动请求集合。

## 10.18 面试追问

面试官问“为什么要做 batched prefill”，先回答：把多条 prompt 组成 batch，一次 forward 得到每条请求的首 token logits 和初始 KV Cache，通常有机会提高整体吞吐；但要看排队、prompt 长度差异、显存与 TTFT。

若追问“不同长度如何一起输入”，说明 tokenizer 把输入补成矩形 tensor，mask 标记 padding；decoder-only 批量生成通常使用左 padding，使每一行最后一列都是最后一个真实 token。若必须右 padding，就从每行 mask 中找到最后一个有效位置，不能直接切 `logits[:, -1, :]`。

若追问“pad 和 EOS 是同一个 ID 怎么处理”，强调不要根据 token ID 反推 mask，直接使用 tokenizer 返回的 `attention_mask`。若问 cache 如何对应请求，回答 cache 的 batch 行和 request ID 顺序必须一致；重排、移除请求时要同步调整每一层状态。

最后补充 trade-off：按长度分桶、token budget 或 chunked prefill 能缓解 padding 和长 prompt 阻塞，但会改变排队、调度与首 token 延迟；需要在目标请求分布下压测，而不是只依据公式判断吞吐。

## 10.19 小练习

1. 用长度为 3、5、2 的三个假 prompt，分别画出左 padding 和右 padding 的 `input_ids`、`attention_mask`，标出每行用于预测首 token 的 logits 位置。
2. 静态阅读 tokenizer 返回值，确认 EOS 与 pad token ID 相同时，真实 EOS 和 padding 的 mask 是否仍能区分。
3. 为第 10.8 节的 gather 函数写输入输出示例，覆盖左 padding、右 padding 和全 padding 三种情形；说明为什么最后一种应报错。
4. 按第 10.13 节计算长度为 `10, 20, 30, 4000` 的 batch 输入位置 padding 比例，并说明这个数不等于 attention FLOPs 浪费比例。
5. 对照目标模型的 `forward` 参数，确认 `position_ids`、`cache_position`、`attention_mask` 和 cache 的版本要求；记录不匹配时你会查哪个官方接口。
6. 给等待队列和一轮 token budget，写一条组成 prefill batch 的规则，并说明它怎样权衡短请求等待时间、长请求公平性和吞吐。

## 10.20 本章小结

Batched prefill 把多条 prompt 整理成一个 batch，一次 forward 得到每条请求的首 token logits 和初始 KV Cache。正确处理它要对齐四件事：输入行、attention mask、位置编号和 request ID。左 padding 让 decoder-only 生成更容易统一取末位置 logits；右 padding 可以在 prefill 时显式 gather，但接续 decode 还要维护每行的位置和 cache 状态。

padding 会把较短 prompt 扩成矩形张量，长短差异太大时浪费明显。长度分桶和 token budget 能控制浪费，chunked prefill 则把长 prompt 的工作拆到多轮；这些方案会影响等待、TTFT 和调度。下一章继续把静态 batch 扩展到 batched decode，让多个请求在 cache 上逐 token 前进。

## 本章面试题

**Q1：Batched prefill 怎样把多个输入一起处理？**
回答要点：将多请求 prompt token 拼成 batch/展平 token（或 ragged/flash attention 变长），计算 Q/K/V/注意力/FFN 一次；需 padding/varlen/attention mask/位置/KV 写入/请求边界/输出分离，否则串请求/错位置。

**Q2：Batched prefill 的主要收益和代价是什么？**
回答要点：收益是 GPU 利用率/吞吐/权重读取摊薄/kernel 效率；代价是 padding/变长/显存/KV/请求等待/尾延迟/调度/需要知道请求长度/排队；不是所有请求批越大越好，需 SLO/负载/显存。

**Q3：变长输入怎样做 mask/位置/注意力隔离？**
回答要点：用 padding mask/位置 id/attention mask/block-diagonal mask/packed sequence 界限/cu_seqlens 等隔离请求，防止看到其他请求；位置每请求起 0；输出/pooling/采样按有效区间；特殊 token/工具/图片模板/多模态块不能混。

**Q4：Batched prefill 的 KV Cache 怎样写入/对齐？**
回答要点：每请求分配 KV/位置/长度，把各自 token 的 K/V 写到自己槽位；请求边界/块/偏移/对齐/尾段/打包；变长与分页/连续/预分配；共享前缀/隔离/权限/取消；错误会串/覆盖/漏。

**Q5：为什么 batched prefill 对 TTFT/队列/调度有影响？**
回答要点：长输入占计算/显存/KV，批等待/拼接可能延迟短/高优请求；大 batch 降低单 token 成本但增加首 token 等待/尾；需长度/优先级/抢占/分块/chunked/prefill-decode 调度和准入。

**Q6：Batched prefill 与 decode 批处理有什么不同？**
回答要点：prefill 多 token/大计算/并行/一次性 KV 写；decode 每步少量 token/读 KV/访存/逐 token 输出；两者形状/资源/kernel/调度/延迟不同，同批混合需 chunked/P-D/优先级，否则互相干扰。

**Q7：Batched prefill 的显存峰值由什么决定？**
回答要点：权重/token 数/隐藏/前向激活/注意力/中间/临时/累计长度/varlen padding/最大长度/KV/请求混合/精度/重算/主存碎片；长输入/批/大模型/多模态会超显存；需分块/重算/offload/限制/准入/调度。

**Q8：实现 batched prefill 时怎样验证请求隔离/正确性？**
回答要点：单请求 vs batched 输出/logits/KV 一致（同 seed/greedy），不同长度/顺序/padding/位置/多轮/多模态/停止；确保无 cross-attention/错位/KV 串；释放/取消后不影响其他；保存测试/版本。

**Q9：Batched prefill 的批大小/变长怎样选择？**
回答要点：按 SLO/GPU/显存/上下文/长度分布/模型/内核/队列/吞吐/延迟；固定 batch/动态/packed/分块；权衡 TTFT/吞吐/尾延迟/公平/KV；压测曲线与真实负载，基准固定。

**Q10：从单请求到 batched prefill 需要改哪些架构层？**
回答要点：请求对象/队列/调度/输入打包/tokenizer/KV 分配/attention/mask/位置/输出/采样/流式/错误/取消/资源/指标/测试；不仅是加 batch 维，状态/布局/释放/监控都变；保持单请求基线并逐步验证。
