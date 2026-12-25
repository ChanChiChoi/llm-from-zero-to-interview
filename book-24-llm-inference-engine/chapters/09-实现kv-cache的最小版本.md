# 第 9 章：实现 KV Cache 的最小版本

一个服务收到 prompt 后，模型先处理整段输入，再一个 token 接一个 token 地生成。如果每次生成新 token 时都把整段历史重新送进模型，前面的内容就会反复计算。KV Cache 的做法是把已经算过的 key 和 value 留下来，让下一轮接着用。

先看一条短请求：prompt 有 4 个 token，模型要生成 3 个新 token。普通循环分别处理长度为 4、5、6 的序列；带 cache 的循环处理一次长度为 4 的 prompt，随后每轮只把新 token 送进模型。新 token 的 query 仍要访问已有 K/V，所以 KV Cache 不会让 decode 完全不再读取历史。

## 9.0 本讲范围与资料

本章从单请求、无 padding 的 decoder-only 生成开始，说明 KV Cache 保存什么、prefill 如何建立状态、decode 如何带着状态继续运行，并给出一个按 Hugging Face Transformers v4.57.1 `DynamicCache` 接口写的最小循环。代码需要根据所用模型和库版本核对；本章的代码未在本地运行。

[Transformers v4.57.1 cache 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)给出逐步 forward 时传入 `past_key_values`、`attention_mask` 和 `cache_position` 的示例；[Hugging Face 的 nanoVLM KV Cache 实现文章](https://huggingface.co/blog/kv-cache)和一篇[从零构建 inference server 的实现记录](https://pbelevich.github.io/2025/09/15/Inference_Server_From_Scratch_-_Part_4.html)则展示了怎样把 prefill 与单步 decode 分成两个接口。后者的实现是一个教学项目，不能当成任意模型通用 API。

本章先只管理一个请求的连续 cache。vLLM 的 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)把问题推进到多请求服务：cache 需要按块分配、映射、回收和共享。本章只把它作为后续章节的入口，不把论文中的具体性能数字套到当前部署。

## 9.1 naive loop 的重复计算

在上一章的简单循环中，每轮都把目前生成的完整 token 序列交给模型。假设 prompt 有 4 个 token，接下来要生成 `y₁`、`y₂`、`y₃`：

| 生成目标 | 这一轮模型收到的完整序列 | 模型从头处理的 token 位置数 |
| --- | --- | ---: |
| 预测 `y₁` | $4$ 个 prompt token | $4$ |
| 预测 `y₂` | $4$ 个 prompt token + `y₁` | $5$ |
| 预测 `y₃` | $4$ 个 prompt token + `y₁`、`y₂` | $6$ |

三轮合计把 $15$ 个 token 位置送进模型。prompt 中最初那 $4$ 个 token 的表示每轮都会重新经过各层的线性投影和 MLP。

带 cache 后，流程变成：先处理 4 个 prompt token；得到 `y₁` 后，把 `y₁` 作为下一次模型输入，同时传入 prompt 的 cache；得到 `y₂` 后，再把 `y₂` 作为输入。若目标是输出 3 个 token，就只需再处理前两个新输出作为后续输入，所以线性层和 MLP 处理的位置约为 $4+1+1=6$。最终的 `y₃` 不必再送进模型，因为本轮要返回的 token 已经拿到。

若 prompt 长度为 $N$，本轮输出 $M$ 个 token（$M\ge1$），只统计送入模型各层的 token 位置数：

```math
P_{\mathrm{naive}} = \sum_{t=0}^{M-1}(N+t)
                  = MN + \frac{M(M-1)}{2}
```

```math
P_{\mathrm{cache}} = N + (M-1)
```

这两个式子只是统计 token 位置，不能当作精确 FLOPs 或端到端耗时。尤其要记住：decode 时，新 token 的 query 仍需与历史 cache 中的 key 做注意力计算，并读取对应 value；上下文越长，这部分工作仍会增长。KV Cache 省掉的是重复生成历史 token 的 K/V 和其他逐 token 计算，不是让模型忽略历史。

## 9.2 KV Cache 保存了什么

自注意力层会把每个 token 的表示投影成 query、key、value。生成新 token 时，新 token 的 query 要和当前上下文中所有可见 key 计算注意力，再按注意力权重汇总对应的 value。

因果语言模型中，prompt 里的 token 不能看见后续 token。生成新内容时，旧 token 的可见上下文没有变化，因此它们已经算出的 key 和 value 可以保留。下一步仍要计算新 token 自己的 query、key、value；query 用来读取上下文，新的 key/value 会追加进 cache。

每一层都有自己的 K/V 状态。概念上可写成：

```text
past_key_values[layer] = (key_cache, value_cache)
```

对常见 dense attention 模型，一个便于理解的形状是 `[batch, num_kv_heads, cached_tokens, head_dim]`。MHA 的 KV head 数通常等于 query head 数；GQA/MQA 中 KV head 更少。模型实现可能调整维度顺序、使用专门的 `Cache` 对象，或采用滑动窗口等不同结构，因此阅读具体模型接口时要核对真实布局。

[Transformers cache 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)解释了每层 cache 的更新：当前 token 的 K/V 与历史 K/V 合并，再供当前 query 做注意力。cache 不保存整段可读文本，也不代替模型权重；它保存的是后续注意力会用到的中间张量。

## 9.3 Prefill 和 Decode 中的 cache

第一次处理 prompt 叫 prefill。模型一次读取整段 prompt，计算各层的 K/V，并用最后位置的 logits 预测第一个新 token。

之后的每一轮叫 decode。拿 prompt 长度 $4$、要生成 $3$ 个 token 的例子看状态变化：

| 阶段 | 本轮送入模型的 token | 调用前 cache 长度 | 本轮完成后 cache 长度 | 得到的 logits 用来预测 |
| --- | --- | ---: | ---: | --- |
| Prefill | 4 个 prompt token | 0 | 4 | `y₁` |
| Decode | `y₁` | 4 | 5 | `y₂` |
| Decode | `y₂` | 5 | 6 | `y₃` |

表中 cache 长度是在每层的 token 维度上计数。注意，采样出 `y₁` 的那一刻，它还没有进入 cache；只有把 `y₁` 作为下一次 decode 的输入后，它的 K/V 才会被追加。若 `y₁` 已是 EOS，生成直接结束，不需要再为它计算 cache。

## 9.4 Hugging Face 中的 past_key_values

Transformers 的模型 forward 通常用 `use_cache=True` 请求 cache，并把 cache 作为 `past_key_values` 输入和输出。较早的实现常见逐层 tuple；较新的接口提供 `Cache`、`DynamicCache` 等对象。它们的共同语义是：模型 forward 接收历史状态，并返回更新后的状态；具体类型和必需参数取决于 Transformers 与模型版本。

本章代码按 v4.57.1 文档中使用 `DynamicCache(config=model.config)` 的接口展开。这个版本的自定义循环还要正确传入 `cache_position`，并让 `attention_mask` 覆盖“历史 cache + 本轮输入”的完整长度。官方示例指出，`cache_position` 表示 cache 中 token 的绝对位置，不会因为 padding 而跳过；若处理带 padding 的 batch，不能把它和每条请求的 `position_ids` 混为一谈。[Transformers cache position 说明](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation#cache-position)

## 9.5 修改 ModelWrapper

先把模型调用拆成 `prefill` 和 `decode_one`。这里限定 batch size 为 1、prompt 未 padding，并假设所用模型遵循 v4.57.1 文档的 `DynamicCache`/`cache_position` 调用方式。模型需要已经放在输入所在的设备上；下面的生成循环也假设 tokenizer 返回该设备上的 `torch.LongTensor`。

> 代码状态：静态审阅，未运行。该 wrapper 针对所述 Transformers API 形态；不是所有模型都支持完全相同的参数组合。

```python
import torch
from transformers import DynamicCache


class ModelWrapper:
    def __init__(self, model):
        self.model = model.eval()

    @torch.inference_mode()
    def prefill(self, input_ids):
        # input_ids: [1, prompt_len]；本例不包含 padding。
        attention_mask = torch.ones_like(input_ids)
        cache_position = torch.arange(
            input_ids.shape[1], dtype=torch.long, device=input_ids.device
        )
        past_key_values = DynamicCache(config=self.model.config)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=True,
        )

        next_cache_position = cache_position[-1:] + 1
        next_token_logits = outputs.logits[:, -1, :]
        return (
            next_token_logits,
            outputs.past_key_values,
            attention_mask,
            next_cache_position,
        )

    @torch.inference_mode()
    def decode_one(
        self, token_id, past_key_values, attention_mask, cache_position
    ):
        # token_id: [1, 1]；mask 先扩展到历史长度 + 当前输入长度。
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones((1, 1))], dim=-1
        )
        outputs = self.model(
            input_ids=token_id,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=True,
        )

        next_token_logits = outputs.logits[:, -1, :]
        next_cache_position = cache_position[-1:] + 1
        return (
            next_token_logits,
            outputs.past_key_values,
            attention_mask,
            next_cache_position,
        )
```

这里的 logits 会从 `[batch, sequence, vocab]` 取最后位置，变成第八章 sampler 需要的 `[batch, vocab]`。如果把完整三维 logits 直接传给 sampler，接口形状就对不上。

`cache_position` 用来说明本轮新 token 写入 cache 的位置；`attention_mask` 说明当前上下文里哪些位置有效。本例没有 padding，所以 mask 每次只追加一个有效位置。对左 padding、不同请求长度或特殊位置编码的模型，输入构造还要按所用模型的 generation 文档核对，不能把这段单请求代码直接套到 batch。

## 9.6 带 KV Cache 的 generate loop

有了 wrapper 后，循环中只保留“采样、追加、必要时做下一次 decode”三步。假设 `tokenizer_wrapper.encode(prompt)` 返回形状为 `[1, prompt_len]`、位于模型输入设备上的 `torch.LongTensor`；`sampler.sample()` 使用第八章的二维 logits 接口，并返回 `[1, 1]` 的 token ID。

> 代码状态：静态审阅，未运行。该循环依赖第 9.5 节的 wrapper，并限定单请求。

```python
import torch


def generate_with_kv_cache(
    tokenizer_wrapper,
    model_wrapper,
    sampler,
    prompt,
    max_new_tokens=128,
):
    input_ids = tokenizer_wrapper.encode(prompt)
    generated_ids = input_ids

    if max_new_tokens <= 0:
        return tokenizer_wrapper.decode(generated_ids[0].tolist())

    logits, past_key_values, attention_mask, cache_position = (
        model_wrapper.prefill(input_ids)
    )

    for step in range(max_new_tokens):
        next_token_id = sampler.sample(logits)
        generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        is_eos = (
            tokenizer_wrapper.eos_token_id is not None
            and next_token_id.item() == tokenizer_wrapper.eos_token_id
        )
        is_last_step = step + 1 == max_new_tokens
        if is_eos or is_last_step:
            break

        logits, past_key_values, attention_mask, cache_position = (
            model_wrapper.decode_one(
                next_token_id,
                past_key_values,
                attention_mask,
                cache_position,
            )
        )

    return tokenizer_wrapper.decode(generated_ids[0].tolist())
```

prefill 给出第一个新 token 的 logits。采样得到 `y₁` 后，只有当还需要预测 `y₂` 时，才调用 `decode_one(y₁, cache, ...)`。这样既避免重复发送完整历史，也避免生成最后一个 token 后再做一次没有用途的 forward。

## 9.7 更清晰的 prefill/decode 写法

把两种调用写成明确接口后，后续 scheduler 可以区分“新请求要处理整段 prompt”和“已有请求只处理新 token”。接口上要让 cache、mask 和 cache position 随请求一起移动：

```text
logits, state = prefill(prompt_ids)
next_id = sampler.sample(logits)
logits, state = decode_one(next_id, state)
```

其中 `state` 至少包含模型返回的 cache、当前 attention mask 和下一次的 `cache_position`。生产引擎还要把请求 ID、cache 分配记录和停止状态一起管理。本章先不引入批处理、队列或显存块管理。

## 9.8 cache 的显存公式

KV Cache 会随上下文 token 数增长。对每层使用相同 KV head 数、head dimension 和数据类型的常见 dense attention，单个请求的 K/V 数据量可按下面方式估算：

- 每个 token 在每个 KV head 上保存 key 和 value 两份数据，所以有因子 $2$。
- $L$ 层、$H_{\mathrm{kv}}$ 个 KV head、每个 head 维度 $D_h$、每个元素 $b$ 字节。
- 批量里有 $B$ 个等长序列，每个 cache 长度为 $T$。

```math
M_{\mathrm{kv}} = 2 B L T H_{\mathrm{kv}} D_h b
```

如果请求长度不同，$i$ 遍历 batch 中的请求，可以把各自的 cache 长度相加：

```math
M_{\mathrm{kv}} = 2 L H_{\mathrm{kv}} D_h b \sum_i T_i
```

举个可手算的量级：$L=32$、$H_{\mathrm{kv}}=32$、$D_h=128$、$T=4096$，使用 `FP16`（每元素 $2$ 字节），单个请求的 K/V 张量约占 $2\,\mathrm{GiB}$。如果模型其余条件相同但使用 $8$ 个 KV heads，则约为 $0.5\,\mathrm{GiB}$。这说明 MQA/GQA 的 KV head 数会直接影响 cache 容量。

这个公式估的是 cache 数据本身，不是整张 GPU 的显存需求。它没有包括模型权重、临时激活、CUDA/框架 workspace、block 对齐与元数据，也没有考虑模型并行切分、量化、滑动窗口或混合注意力结构。vLLM 的 KV cache 接口会按具体层规格、数据类型和 block 布局计算分配量；部署估算要用目标模型和 runtime 的实际配置复核。[vLLM KV cache interface](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_cache_interface/)

## 9.9 为什么 cache 会影响并发

KV Cache 会占用 GPU 显存，因此同一张卡能同时容纳多少请求，受活跃请求的上下文长度和输出长度影响。一个只生成几十 token 的短请求，与一个带长上下文、持续生成较长答案的请求，cache 占用并不相同。

服务不能只看模型权重是否装得下，还要给 KV Cache 留出预算，并明确新请求到来时怎样处理容量不足：等待、拒绝、暂停/重算、换出到其他内存，或由 block manager 重新分配，都是系统策略。本章的连续 cache 没有这些能力。

从这里可以看到系统升级的原因：单请求只需记住“追加到哪”；多请求还要知道“每个请求占了哪些位置，何时释放，可否复用”。PagedAttention 论文展示了将逻辑 KV block 映射到非连续物理 block 的设计，以及该设计在论文指定负载下的实验；正文只借它引出内存管理问题，不把实验收益当作普遍保证。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)

## 9.10 attention_mask 和 position_ids

自定义生成循环必须持续维护模型用来解释输入位置的信息。

- `attention_mask` 通常用于标记哪些上下文位置有效；它不是完整的因果 mask，因果可见范围还由模型的 causal attention 实现处理。以本章的 Transformers 接口为例，mask 长度要覆盖已缓存 token 和当前输入 token；decode 输入一个新 token 时，长度从 $T_{\mathrm{cache}}$ 增到 $T_{\mathrm{cache}}+1$。
- `cache_position` 指示新输入对应的 cache 绝对位置。本例 prompt 有 $N$ 个 token，首次 decode 的新 token 位置为 $N$，之后每处理一个新 token就递增。它不因 padding 而改变。
- `position_ids` 是模型位置编码使用的输入之一；它如何从 attention mask、padding 和位置编码方案构造，要按具体模型实现处理。它与 `cache_position` 相关，但不是同一个概念。

如果 mask 少加了一列，模型可能把刚输入的 token 当成无效位置；如果 cache position 仍停在旧值，新 K/V 可能被写到错误位置；如果模型使用的位置编码与手写 `position_ids` 不一致，生成质量也会偏离。Transformers v4.57.1 文档专门提醒，自定义 cache forward 要同时匹配 cache length、attention mask 和 cache position。[Cache position 与 mask 示例](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation#cache-position)

## 9.11 cache 和输出一致性

在相同模型和输入下，带 cache 与不带 cache 的路径表达的是同一套自回归计算；正确实现时，两边对应位置的 logits 应在目标数值精度的容差内接近。不要直接要求不同 kernel、数据类型或硬件之间逐位相同。

如果启用了随机采样，极小的 logits 差异也可能改变抽中的 token，之后上下文随之不同，整段文本就可能分叉。排查时先关闭随机采样或固定采样器，比较第一个生成位置的 logits，而不是先凭最终文本猜原因。

建议按这个顺序检查：

1. 确认两条路径拿到的 prompt token IDs 一样。
2. 先比较 prefill 最后位置的 logits：无 cache 路径用完整 prompt forward，cache 路径用 prefill 输出。
3. 每一步记录 cache length、`input_ids` 长度、`attention_mask` 长度和 `cache_position`，确认新 token 只进入一次。
4. 确认 `past_key_values` 来自同一请求、同一模型；不要把一个请求的 cache 误传给另一个请求。
5. 再检查模型要求的位置输入、EOS/停止逻辑，以及缓存数据的 device 和 dtype。

若 logits 有明显差异，先缩小到单请求、无 padding、固定模型版本的路径。只有在这些条件下 cache 与非 cache 结果接近后，才引入 batch、不同 padding、并发调度和量化等变量。

## 9.12 这个版本还缺什么

本章使用的是易理解的单请求 `DynamicCache` 路径。它展示状态如何增长，但没有针对高并发服务做内存布局和调度优化。比如动态拼接 K/V 的简单实现可能为增长后的张量重新分配/复制；生产实现可采用预分配、分块或专用 kernel，具体取舍取决于框架和硬件。[Transformers cache 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)介绍了 dynamic 与 static cache 等存储方式。

还没有处理：不同长度请求的 batch、按需分配和释放、padding、请求取消、显存预算、抢占、prefix reuse、分块存储、量化 cache、跨设备迁移和多卡切分。后续章节会分别补上 batched prefill/decode、KV block manager、PagedAttention 与 prefix cache。

## 9.13 常见误区

1. **KV Cache 减少模型权重显存。** 它保存中间 K/V 张量，会增加 cache 占用；它省的是对历史 token 的重复计算。
2. **开了 cache 后 decode 不再读取历史。** 新 query 仍要和历史 key/value 做注意力；只是不再重新计算旧 token 的 K/V。
3. **decode 阶段可以把完整历史和 cache 一起传入。** 在本章接口里，传入完整历史会重复处理已经缓存的部分；通常只传尚未进入 cache 的新 token。
4. **只传最新 token 就够了。** 模型还需要正确的 cache、mask 和 cache position；状态缺一项都可能算错。
5. **有 cache 后显存一定更省。** Cache 是额外状态；长上下文、高并发时它可能先于计算能力成为容量瓶颈。
6. **单请求 cache 代码就是生产 cache manager。** 生产系统还要分配、释放、准入、复用、回收并隔离多个请求的 cache 状态。

## 9.14 面试追问

面试官问“KV Cache 为什么能加速 decode”，可以沿一轮请求回答：prefill 对 prompt 计算各层的 K/V；预测下一个 token 时，新 query 仍会读取历史 K/V；下轮只把新 token 送进模型，并把它新算出的 K/V 追加到 cache。因此历史 token 不必每轮重算，但 cache 需要额外显存，decode 的注意力仍需读取历史。

若追问“KV Cache 大概占多少显存”，说明估算条件后给出：$2 \times B \times L \times T \times H_{\mathrm{kv}} \times D_h \times b$。解释因子 $2$ 来自 K 和 V，再说明这是 cache 张量的近似字节数；模型结构、KV dtype、并行切分、block 对齐和运行时 workspace 会改变实际显存。

若追问“打开 cache 后输出错了怎么查”，先用固定 token IDs 关闭随机性，对比 prefill logits；再检查每层 cache 是否每次只增长本轮新 token、mask 长度是否覆盖 past+current、cache position 是否递增，以及 cache 是否串到别的请求。这样能把问题定位到计算状态，而不是只观察最终句子。

## 9.15 小练习

1. prompt 有 $4$ 个 token，要输出 $3$ 个 token。分别列出 naive loop 与带 cache loop 每次送进模型的 token，并解释 decode query 还会访问哪些历史 K/V。
2. 手工追踪 `prefill -> 采样 y₁ -> decode y₁ -> 采样 y₂`：写出每步调用前后 cache length、`attention_mask` 长度和 `cache_position`。
3. 按第 9.8 节的条件计算 32 层、32 KV heads、head dim 128、FP16、上下文 4096 的单请求 cache 量级；再将 KV heads 改成 8，说明变化来自哪里。
4. 在本地目标模型上实现 cache 与非 cache 两条路径的首步 logits 对比。固定模型版本、输入 IDs、设备和 dtype；先报告最大绝对差，再测试 greedy 输出，不要先用自由采样文本判断正确性。
5. 故意漏掉 decode 时新增的 attention mask 位置，或让 cache position 不递增。观察首个异常出现在哪个位置，并写出能直接定位问题的状态日志。

## 9.16 本章小结

KV Cache 把每层历史 token 的 K/V 保存下来。prefill 输入完整 prompt 并建立 cache；decode 输入尚未处理的新 token，读取历史 cache，再追加本轮的 K/V。它减少重复计算，但新 query 仍要访问历史 K/V，并且 cache 会消耗随上下文和活跃请求增长的显存。

从最小实现升级到 serving engine，关键任务会从“缓存怎么增长”变成“多请求如何分配、释放、复用和隔离 cache”。下一章从单条请求扩展到多个 prompt 一起 prefill，开始处理 batch 中不同长度请求带来的输入与 mask 管理。

## 本章面试题

**Q1：最小 KV Cache 保存什么、怎样在生成中复用？**
回答要点：每层历史 token 的 K/V（形状/精度/设备/头/维）、当前位置/长度；prefill 建立当前 K/V，decode 每步只算新 token K/V 再拼历史或按位置读写；依赖 mask/位置/层/模型结构，避免重算旧 token。

**Q2：为什么 KV cache 能降低 decode 计算却不减少显存？**
回答要点：复用已算 K/V，省去每步重算历史的前向；但缓存需存每 token 每层 K/V，随上下文/并发/输出线性增长，decode 还要读取，显存/带宽可能成为新瓶颈；容量受限会限制并发/上下文。

**Q3：最小 KV cache 的数据结构/赋值/索引怎样写？**
回答要点：按层/head/位置存 tensor 或列表，维护 seq_len/可用位置/最大容量；prefill 写入 prompt 位置，decode 写入新位置并 attention 读取 0..t；padding/batch/设备/ dtype/连续性/并发/释放；教学版可用拼接但效率/内存差。

**Q4：连续 KV Cache 有哪些浪费？**
回答要点：按最大长度预留/连续内存会导致内部/外部碎片、未用尾、复制/重分配、共享难、变长/取消污染；块/分页分配按需/共享/释放节省但增加块表/管理/内核；minimal 实现可先暴露浪费作为升级动机。

**Q5：KV cache 与位置编码/attention mask 怎样配合？**
回答要点：attention 需考虑历史可见性/因果/position/长度/ padding；位置被正确编码/传入；新 token mask 防看到未来/padding；层/头/多头/变长批；位置/长度错误会生成错乱但未必报错。

**Q6：生成中出现错误/停止/取消怎样清理 KV？**
回答要点：停止/异常/取消/断连/超时释放该请求 KV/块/位置/并发，避免泄漏/复用污染；状态/错误可复现；KV 引用计数/并发/批解绑；重试/重新请求从新 KV；区分 output 与上下文。

**Q7：KV cache 在批处理中如何变复杂？**
回答要点：不同请求长度/停止/最大长度/顺序/KV 容量/分页/共享/隔离/调度/批执行；需要 padding/position/有效长度/独立停止/释放/公平；batch 统一张量/复制/内存；minimal 可限制 batch/固定长度过渡。

**Q8：长上下文/滑动窗口/分块对 KV 的影响是什么？**
回答要点：缓存随上下文线性增长；滑动/Wy/前缀/压缩/稀疏/递归状态改变存什么/多长/如何读；有损/有偏/位置/质量/位置外推/边界/共享需验证，不能静默截断关键内容；显存/延迟/容量。

**Q9：最小 KV 实现的性能瓶颈和升级方向？**
回答要点：列表拼接/重分配/拷贝、连续分配浪费、每层重复、同步 decode、小 batch、未融合 kernel、显存/带宽；升级到预分配/块/分页、批、continuous batching、prefix cache、量化/压缩、并行、chunked prefill；每步对照正确性/指标。

**Q10：怎样测试 KV cache 正确性和显存？**
回答要点：固定模型/输入/seed，对比无 KV 重算与带 KV 输出/ logits/隐藏/误差；覆盖不同长度/停止/批/位置/因果/空白/特殊/多轮；测 KV 大小/显存/峰值/泄漏/释放/速度，记录配置/硬件/精度。
