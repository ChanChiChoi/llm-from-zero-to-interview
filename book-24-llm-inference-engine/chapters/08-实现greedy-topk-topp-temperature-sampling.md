# 第 8 章：实现 greedy、top-k、top-p 和 temperature sampling

模型每一步都会给词表里的 token 打分。推理框架拿到这些分数后，还要决定下一个 token 怎么选：始终取最高分，还是按概率随机抽一个；如果随机抽，又要不要先屏蔽一部分候选。

这一步由 sampler 负责。本章沿着同一组候选 token，从模型分数走到最终 token ID，再把过程写成一个最小实现。示例中的 token 名称和概率都是教学数据，不是某个真实模型的输出。

## 8.0 本讲范围与资料

本章讨论单次 decode 中“选下一个 token”的逻辑：greedy、temperature、top-k、top-p、它们的组合，以及 sampler 在推理服务中的位置。生成循环、KV Cache 和请求调度已经由前后章节负责；这里不会把采样参数讲成模型质量的保证。

接口口径会随框架变化。Transformers 把 `do_sample=False` 的单 beam 路径列为 greedy，把 `do_sample=True` 的单 beam 路径列为 multinomial sampling；vLLM 则通过每个请求的 `SamplingParams` 暴露 temperature、top-k、top-p 和 seed。写业务配置或排查线上差异时，要以实际框架版本的参数说明为准，而不是只看参数名字。[Transformers generation 文档](https://huggingface.co/docs/transformers/main_classes/text_generation)；[vLLM SamplingParams 文档](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)

Top-p，也叫 nucleus sampling，最初是为从概率分布的动态高概率区域抽样而提出的。原论文报告了特定模型和文本生成实验的观察；这不等于 top-p 对所有模型、任务和提示都能改善质量。[Holtzman 等人的论文](https://arxiv.org/abs/1904.09751)

## 8.1 为什么要单独实现 sampling

上一章的 generate loop 已经能循环调用模型，但它把选 token 写成了固定的 greedy。把这一步单独封装，模型计算和 token 选择就有了清楚的边界：

```text
输入 token IDs
    -> 模型计算下一步 logits
    -> sampler 处理候选并选出 token ID
    -> generate loop 追加 token，继续下一轮或停止
```

这个拆分让同一份模型计算可以配不同选择策略，也让排查更具体：如果 token 不符合预期，可以先确认模型给出的 logits，再检查 sampler 是否改变了分数、候选集合或随机抽样结果。

真实服务还要知道“这组 logits 属于哪个请求”和“这个请求使用什么参数”。所以 sampler 接收的不只是分数，还需要与请求对应的采样配置；停止条件、流式发送和 KV Cache 生命周期仍由其他组件配合完成。

## 8.2 logits、概率和采样

模型输出的 logits 是候选分数，不是概率。为了看清选择过程，先用一个排障助手作例子：模型读到“压测延迟偏高，先……”后，下一 token 的四个候选分数经过 softmax，得到下面这组教学概率。

| 候选 token（显示文本） | 教学概率 | 按概率从高到低的累计值 |
| --- | ---: | ---: |
| `检查` | $0.52$ | $0.52$ |
| `确认` | $0.28$ | $0.80$ |
| `补充` | $0.14$ | $0.94$ |
| `——` | $0.06$ | $1.00$ |

真实候选是 token ID；表里的汉字只是为了便于阅读。一个 token 可能是完整词，也可能只是词的一部分。这个表仅用于复走算法。

softmax 把分数变成总和为 1 的概率。记第 $i$ 个候选的 logit 为 $z_i$，那么它的概率是：

```math
p_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}
```

若直接按这组概率抽样，`检查` 最常被抽到，但其他三个候选仍有机会。比如把 $0$ 到 $1$ 划成四段：`检查` 占前 $0.52$，`确认` 占接下来的 $0.28$，依此类推。一次随机数抽到哪一段，就选中对应 token。实际框架会用张量算子完成抽样，不需要真的画线。

因此，“概率最高”不等于“本次一定选中”。[PyTorch `torch.multinomial` 文档](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html)说明它按每一行的权重分布抽取索引；输入权重需要非负、有限且总和非零。下面的实现会先用 softmax 得到可抽样概率。

## 8.3 Greedy Decoding

Greedy 每一步都取当前 logits 最大的 token。沿用上表，它会选 `检查`。

> 代码状态：静态审阅，未运行。以下是单步选择片段，输入形状为 `[batch_size, vocab_size]`。

```python
def greedy_select(next_token_logits):
    # next_token_logits: [batch_size, vocab_size]
    return next_token_logits.argmax(dim=-1, keepdim=True)
```

为什么 logits 可以直接 `argmax`，不必先做 softmax？softmax 不会改变候选的大小顺序，因此最大 logit 对应最大概率。省去 softmax 只是少做一步计算；greedy 的关键仍是“每一步只选当前最可能的 token”。

它适合做可重复的基线，例如验证请求路径、比较模型版本或排查采样差异。它不保证整段回答是全局最优：这一轮最高分的 token 会改变下一轮输入，后续选择也随之改变。开放式续写中，逐步只取最高分有时会变得单调或重复，但这取决于模型、提示和任务，不是每次都会发生。原始 nucleus sampling 论文也用具体生成实验讨论了局部高概率解与文本退化现象；论文结果应按其模型与实验条件理解。

## 8.4 Temperature

现在不屏蔽任何候选，只改变分布本身。temperature 的做法是先把每个 logit 除以正数 $T$，再做 softmax：

```math
p_i(T) = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}
```

前面的概率表可以还原成一组等价 logits：$z_i = \ln(p_i)$。因此，把概率取平方再归一化，等价于用 $T=0.5$；把概率开平方再归一化，等价于用 $T=2$。同一组候选大致会变成：

| 候选 | $T=0.5$：分布更集中 | $T=1$：原分布 | $T=2$：分布更平 |
| --- | ---: | ---: | ---: |
| `检查` | $0.727$ | $0.520$ | $0.386$ |
| `确认` | $0.211$ | $0.280$ | $0.283$ |
| `补充` | $0.053$ | $0.140$ | $0.200$ |
| `——` | $0.010$ | $0.060$ | $0.131$ |

表中的小数经过四舍五入。降低温度会把更多概率集中到高分候选；升高温度会拉平分布，让较低分候选更容易被抽到。正温度不会改变候选的分数排序，只改变它们抽中的相对机会。

$T=1$ 保持原分布。$T=0$ 不能拿来做除法；在本章的接口里，温度为 0 时直接走 greedy。不要把所有框架都假设成相同接口：例如 vLLM 文档把零温度定义为 greedy，而 Transformers 明确用 `do_sample` 在 greedy 与 multinomial sampling 之间切换。实际调用时要检查最终生效的生成配置。[vLLM 参数说明](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)；[Transformers decoding strategy 说明](https://huggingface.co/docs/transformers/main_classes/text_generation)

temperature 只改变选择分布，不会提升模型本身的知识或能力。温度升高后回答是否更有创意、更准确或更差，都需要按任务评估，不能只凭参数值推断。

## 8.5 Top-k Sampling

Top-k 控制候选数量：每一步只让分数最高的 $k$ 个 token 进入后续抽样。用上表设 $k=2$，留下 `检查` 和 `确认`；它们原来的概率和是 $0.80$。屏蔽其余候选后，softmax 会在留下的候选上重新归一化：

| 候选 | 筛选前 | Top-k 后的抽样概率 |
| --- | ---: | ---: |
| `检查` | 0.52 | $0.52 / 0.80 = 0.65$ |
| `确认` | 0.28 | $0.28 / 0.80 = 0.35$ |
| `补充` | $0.14$ | $0$ |
| `——` | $0.06$ | $0$ |

这个策略的优点是数量好控制：最多从 $k$ 个候选中选。它的代价是 $k$ 不会随当前分布改变。若一个位置只有一个候选明显占优，固定保留 $50$ 个可能放进很多几乎不会用到的 token；若当前分布很平，固定保留 $2$ 个又可能删掉不少合理选择。

一个简单实现如下。这里把 `None` 或 0 约定为不启用 top-k，实际框架的关闭值要以对应版本文档为准。

> 代码状态：静态审阅，未运行。以下片段仅实现 top-k 掩码；完整单步 sampler 见第 8.7 节。

```python
def apply_top_k(logits, top_k):
    if top_k is None or top_k == 0:
        return logits
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    k = min(top_k, logits.size(-1))
    indices = torch.topk(logits, k, dim=-1).indices
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep.scatter_(-1, indices, True)
    return logits.masked_fill(~keep, float("-inf"))
```

这里通过 `topk` 返回的索引建立保留掩码，所以最多保留 $k$ 个位置。若多个 token 的分数正好相同并挤在第 $k$ 名边界，具体选中哪些并列项由底层 `topk` 的实现决定；不要假设不同设备或实现一定用相同顺序打破并列。

## 8.6 Top-p Sampling

Top-p 不固定候选数量，而是从最高概率开始累加，留下累计概率首次达到或超过 $p$ 的最小候选集合。上表设置 $p=0.90$：前两个候选累计到 $0.80$，还不够；加上第三个后到 $0.94$，于是保留前三个。跨过阈值的那个候选也要保留。

过滤后重新归一化，三个候选的抽样概率约为 $0.52 / 0.94 = 0.553$、$0.28 / 0.94 = 0.298$ 和 $0.14 / 0.94 = 0.149$。若这一轮随机抽样对应的累计位置是 $0.70$，落在第二段，因此选中 `确认`。这个具体抽样值只用来说明执行过程；下一次抽样可能不同。

这就是 top-p 与 top-k 的区别：top-k 固定保留数量，top-p 固定保留概率质量。面对尖锐分布，top-p 可能只留下一个候选；面对平坦分布，它可能留下更多候选。实际框架还可能设置最少保留 token 数等边界规则，例如 [Transformers 的 TopPLogitsWarper](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py)提供 `min_tokens_to_keep`，所以要以实现版本为准。[Transformers 的 top-p 参数说明](https://huggingface.co/docs/transformers/main_classes/text_generation)把它定义为累计概率达到或超过阈值的最小高概率候选集合；[vLLM SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)也把 top-p 暴露为每个请求的抽样参数。

## 8.7 组合顺序

把前面几种操作放进同一条路径，本章选择的教学顺序是：

```text
取最后一个位置的 logits
  -> temperature 缩放
  -> top-k 屏蔽候选
  -> top-p 按当前剩余分布屏蔽候选
  -> softmax 归一化
  -> multinomial 抽取一个 token ID
```

top-k 与 top-p 的顺序不是可以忽略的细节。假设四个 token 的概率依次为 $0.40、0.30、0.20、0.10$，同时设置 `top_k=2`、`top_p=0.50`：

- 先做 top-k，留下前两个并在二者之间归一化，概率变成约 $0.571、0.429$；此时 top-p 只需留下第一个。
- 若先做 top-p，前两个累计为 $0.70$，所以留下两个；随后 top-k 仍留下两个。

同一组参数、不同执行顺序得到了不同候选集合。本章代码采用“temperature → top-k → top-p”；这是一份明确的教学实现约定，不代表所有推理框架都固定采用同一顺序。处罚项、禁用 token、语法约束等其他 logits 处理也会影响最终候选分数或集合。比较两个框架时，应核对目标版本的参数定义和处理链，而不是只比较参数名字。

下面的单步实现把输入约定为 `[batch_size, vocab_size]`：每一行对应一个请求当前需要选择的下一个 token。它包含本章讨论的四种策略，不包含 repetition penalty、语法约束、停止条件或生产级优化。

> 代码状态：静态审阅，未运行。该函数是本章的单步教学实现，依赖 PyTorch；它不覆盖真实 engine 的所有 logits processor，也没有在 GPU 或具体模型上验证。

```python
import math

import torch


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    if top_k is None or top_k == 0:
        return logits
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    k = min(top_k, logits.size(-1))
    indices = torch.topk(logits, k, dim=-1).indices
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep.scatter_(-1, indices, True)
    return logits.masked_fill(~keep, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    if top_p is None:
        return logits
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if top_p == 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(
        logits, descending=True, dim=-1
    )
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # 若某 token 之前的累计值还小于 top_p，就保留它；因此会留下跨过阈值的 token。
    cumulative_before = cumulative_probs - sorted_probs
    keep = cumulative_before < top_p
    filtered_sorted_logits = sorted_logits.masked_fill(
        ~keep, float("-inf")
    )
    filtered_logits = torch.full_like(logits, float("-inf"))
    return filtered_logits.scatter(
        -1, sorted_indices, filtered_sorted_logits
    )


def sample_next_token(
    next_token_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """从 [batch_size, vocab_size] 的 logits 中选一个 token ID。"""
    if next_token_logits.ndim != 2:
        raise ValueError("expected logits with shape [batch_size, vocab_size]")
    if torch.isnan(next_token_logits).any() or torch.isposinf(next_token_logits).any():
        raise ValueError("logits must not contain NaN or positive infinity")
    if not torch.isfinite(next_token_logits).any(dim=-1).all():
        raise ValueError("each row must contain at least one finite logit")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k must be a non-negative integer or None")
    if top_p is not None and (
        not math.isfinite(top_p) or not 0.0 < top_p <= 1.0
    ):
        raise ValueError("top_p must be in (0, 1]")

    # 温度为 0 时直接走 greedy，不能执行除法。
    if temperature == 0.0:
        return next_token_logits.argmax(dim=-1, keepdim=True)

    # 用 fp32 做采样分布计算；模型 forward 仍可使用自己的计算精度。
    logits = next_token_logits.float() / temperature
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)

    if not torch.isfinite(logits).any(dim=-1).all():
        raise ValueError("sampling filters removed every token in a row")

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
```

循环中的调用位置只需要把模型最后一个序列位置的 logits 交给 sampler：

```python
next_token_logits = model_logits[:, -1, :]
next_token_id = sample_next_token(
    next_token_logits,
    temperature=0.7,
    top_k=40,
    top_p=0.9,
)
generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
```

这是接在上一章 generate loop 中的代码片段，不是单独完整程序；该片段静态审阅，未运行。`model_logits` 的最后一维必须与 tokenizer 的词表 ID 对齐，否则 sampler 即使返回整数，也会选错 token。

## 8.8 Sampler 类

把参数收在一个对象里，可以让 generate loop 不必知道每种过滤的细节。下面是接续上段实现的结构示意：

> 代码状态：静态审阅，未运行。以下片段依赖第 8.7 节的 `sample_next_token`。

```python
class Sampler:
    def __init__(self, temperature=1.0, top_k=None, top_p=1.0):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def sample(self, next_token_logits, generator=None):
        return sample_next_token(
            next_token_logits,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            generator=generator,
        )
```

在真实服务中，采样参数通常属于请求，而不是整个模型实例的永久全局设置。这里的简单类只保存一组参数；批量服务需要让每一行 logits 和对应请求的参数保持对齐。第 11 节会回到这个问题。

## 8.9 随机种子和可复现性

greedy 不需要随机抽样；top-k/top-p 加 multinomial sampling 则会消耗随机数。最小脚本可以给抽样器传入显式 generator：

```python
generator = torch.Generator(device=next_token_logits.device)
generator.manual_seed(1234)
next_token_id = sample_next_token(
    next_token_logits,
    temperature=0.7,
    generator=generator,
)
```

这是调用示意，静态审阅，未运行。`torch.multinomial` 支持传入 generator；generator 的设备要与抽样张量匹配。[PyTorch `torch.multinomial`](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html)；[PyTorch Generator 文档](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html)

固定 seed 只能固定随机数序列的起点，不能自动固定所有会影响 token 的条件：模型权重和版本、输入模板、最终 token IDs、每一步 logits、采样参数、随机数消耗顺序，以及执行硬件和数值路径都可能影响结果。若多个请求共用一个随机数流，一个请求多抽一次就可能改变后续请求拿到的随机数；所以服务实现要明确 generator 与请求的关系，而不能只在进程启动时调用一次 `manual_seed` 就认定线上输出完全可复现。

这不是说线上一定无法复现。以当前 vLLM 文档为例，它明确说明默认不保证复现；离线模式可使用确定性调度或 batch invariance，在线模式可启用 batch invariance，并把保证范围限制在同硬件、同 vLLM 版本等条件下。[vLLM reproducibility 文档](https://docs.vllm.ai/en/stable/usage/reproducibility/)。PyTorch 也指出，浮点计算即使输入相同，在不同版本、提交或平台之间不保证逐位相同；确定性算法设置本身也不一定足以让整个应用可复现。[PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)；[PyTorch deterministic algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)

面试中更准确的说法是：我会把 seed、输入与模型版本、调度/批处理行为和硬件软件范围一起固定，再按目标引擎支持的复现模式验证；是否能复现到 token 级，要看所声明的条件和框架保证。

## 8.10 参数如何影响输出

调参从任务验收开始，不从一组“通用最佳值”开始。比如，排障助手要看建议是否正确、有没有漏掉关键检查；代码助手要看测试是否通过；结构化输出要看 schema 校验通过率。仅看文字是否更丰富，无法判断业务输出是否更好。

可以按下面的顺序做一轮小实验：

1. 固定模型版本、tokenizer、输入模板、提示集和停止条件，先记录 greedy 基线。
2. 一次只改 temperature、top-k 或 top-p 中的一个设置；如果要组合，记录处理顺序和最终生效参数。
3. 对随机采样重复运行多次，统计任务成功率、格式错误、重复/截断、输出 token 数，以及端到端延迟；随机策略的一次输出不能代表整体表现。
4. 选出候选配置后，在目标并发和服务负载下复测。采样策略本身不会减少模型需要执行的 decode 轮数；但它可能改变输出内容、停止时机和 token 数，过滤操作的耗时也应在目标引擎中测量。

这个流程比背一张“问答用 0.7、创作用 1.0”的表更可靠。模型、任务、评估集、提示和框架不同，结果可能不同；如果没有自己的评估数据，就应把参数称为待验证的起点，而不是行业通用最佳配置。

## 8.11 Sampling 和 Serving Engine

在线推理的一个 batch 可能同时装着多个请求。假设调度器本轮把两个请求放入 batch：

| batch 行 | request ID | 配置示意 |
| ---: | --- | --- |
| 0 | `req-A` | `temperature=0`，greedy |
| 1 | `req-B` | `temperature=0.7`，`top_p=0.9` |

模型一次 forward 返回两行 logits，sampler 必须分别按 `req-A`、`req-B` 的规则处理。如果动态调度下一轮改变了 batch 排列，请求 ID、logits 行、采样参数和随机数状态也必须一起正确重排。若配置错位，模型仍会正常生成 token，但某个请求会悄悄用上别人的采样参数；排查时应记录本轮 `row -> request ID -> sampling params` 的映射。

当前 vLLM API 把 `SamplingParams` 作为生成请求参数，并提供 seed、temperature、top-k、top-p、logprobs、停止条件和结构化输出等字段；这说明真实 sampler 要和请求配置及其他 logits 处理协作，而不只是一个全局 `torch.multinomial` 调用。[vLLM SamplingParams 文档](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)。这属于 vLLM 当前接口实例，不是所有 engine 的固定 API。

本章的函数对一个 batch 的所有行使用同一组标量参数。要支持每个请求不同的参数，真实 engine 可以按配置分组，也可以实现逐行向量化处理；具体方式取决于调度与 sampler 的接口。语法约束、禁用 token、logprobs 和输出停止策略也需在正确阶段接入，不能假设它们都由 top-p 负责。

## 8.12 常见误区

1. **temperature 越高，回答越好。** 温度改变候选概率，不增加模型能力；质量要按任务目标评估。
2. **top-p 就是每个 token 的概率都大于 $p$。** 它按从高到低的累计概率决定保留集合，跨过阈值的候选也保留。
3. **top-k 和 top-p 可以互换。** 一个固定候选数量，一个固定累计概率质量；组合时处理顺序也会改变结果。
4. **`temperature=0` 就是把 logits 除以 0。** 实现应把它作为 greedy 分支处理；参数是否启用随机采样还要看具体 API。
5. **seed 相同就能保证任意线上环境输出相同。** 还要固定输入、版本、执行顺序和随机数状态，并核对框架在目标模式下提供的复现范围。
6. **采样只影响文字质量。** 它可能影响 EOS/stop 命中、输出长度和运行时间；方向不固定，要记录输出 token 数和延迟再判断。

## 8.13 面试追问

面试官问“top-k 和 top-p 有什么区别，怎么选”时，可以沿一轮 decode 回答：模型先给词表 token 打 logits；temperature 改变 softmax 后的概率；top-k 按数量删候选，top-p 按累计质量删候选；最后在保留集合上重新归一化并抽样。前者容易控制候选上限，后者的候选数随分布变化。组合时顺序会改变候选集合，所以要看框架实现。

若继续追问“线上结果和离线结果为什么不一致”，可以按排查顺序回答：

1. 对齐模型权重/版本、tokenizer、chat template 和最终输入 token IDs。
2. 检查线上实际生效的 `do_sample`、temperature、top-k、top-p、penalty、停止条件和结构约束。
3. 对比第一个不同 token 之前的 logits 或 logprobs，判断差异从模型计算、候选过滤还是随机抽样开始。
4. 核对请求在 batch 中的行映射、随机数状态、并发/调度模式和硬件软件版本。
5. 先在受控的单请求、固定配置路径复现，再逐项恢复生产条件，记录复现结论适用的范围。

如果被问到“固定 seed 后还会有差异吗”，不要只回答“会”或“不会”。先说 seed 管随机数起点，再说明推理服务还包含批处理、调度、浮点计算和框架版本等条件；最后给出目标系统实际支持的复现保证。

## 8.14 小练习

1. 用第 8.2 节的概率，分别手算 greedy、top-k=2 和 top-p=0.90 的保留集合与过滤后概率。
2. 用 temperature 表中的概率，解释为什么 $T=0.5$ 后 `检查` 更容易被选中；说明它是否改变了候选分数排序。
3. 设计两个不同形状的分布：一个由单个 token 占绝大多数概率，一个较为平坦。比较同一个 top-k 和 top-p 参数留下多少候选。
4. 阅读本章单步实现，给它补充 logits 形状错误、整行都被屏蔽、`top_k` 大于词表大小等边界检查。运行代码前先核对本机 PyTorch 版本和输入设备；本章没有替读者执行该实现。
5. 设想线上 batch 中两个请求的采样参数被交换。写出你会增加的日志字段，以及如何用“首个不同 token”缩小故障范围。
6. 对一个固定评估集比较 greedy 和两组 sampling 参数。除人工观感外，选出适合任务的成功率、格式有效率、输出长度和延迟指标；多次采样后再下结论。

## 8.15 本章小结

Sampler 接在模型 logits 与 generate loop 之间：greedy 取最大分，temperature 改变分布形状，top-k 固定候选数量，top-p 固定候选累计概率质量；过滤后要在剩余候选上重新归一化，再按概率抽样。

工程上要明确参数属于哪个请求、采样处理顺序是什么、随机数状态怎样管理，以及能在什么条件下复现。参数没有跨模型和任务通用的最佳值；用固定评估集检查质量、输出长度和延迟，才能把一次实现变成可讨论的工程选择。

下一章开始实现 KV Cache 的最小版本，继续沿 generate loop 中不断增长的上下文追踪每一轮重复计算的部分。

## 本章面试题

**Q1：Greedy、top-k、top-p 和 temperature sampling 的区别是什么？**
回答要点：Greedy 取最高概率/argmax，确定；temperature 缩放 logits 改变分布锐度（高温度更随机，低更集中）；top-k 只保留概率最高的 k 个；top-p 保留累计概率达 p 的最小集合再归一化/采样；可组合/顺序需固定。

**Q2：Temperature 怎样影响生成与复现？**
回答要点：低温更接近贪心/稳定但可能重复/无趣；高温更多样但错误/幻觉/失控/格式破坏；需按任务/质量/多样性/安全选择，固定 seed/采样参数/版本才能复现；不同框架温度实现/数值精度可能不同。

**Q3：Top-k 与 top-p 各有什么优缺点？**
回答要点：Top-k 候选数固定，简单/可控但分布宽窄不适配；top-p 动态候选集，适应概率形状但阈值/候选数变化/极端分布；部分任务用 min-p/typical/repetition penalty/约束解码；配置需/不同框架默认。

**Q4：采样和停止/约束/结构化输出如何冲突？**
回答要点：temperature/随机降低结构化输出/JSON/工具 schema/约束解码/停止 token 的稳定性；需约束 logits/语法/允许 token 与采样兼容，采样后校验/失败重试；不能只提示格式而忽略验证。

**Q5：Repetition penalty/频率惩罚/温度/seed 对质量/复现的影响？**
回答要点：惩罚减少重复但可能破坏必要重复/代码/表格/人名；强度/范围/窗口/实现差异；固定 seed 不保证跨设备/批/版本/浮点确定；记录所有采样参数/框架/精度，评估质量/多样性/安全/格式。

**Q6：Beam search/多候选/重复采样与温度/采样的关系？**
回答要点：Beam 保留多序列按分数/目标选，成本/多样性/长度惩罚/停止/批管理复杂；重复采样生成多候选用验证/投票/选择（self-consistency），合规/随机/成本/选择质量；与 greedy/top-p 比较需固定预算。

**Q7：批采样和逐请求采样怎样实现？**
回答要点：每请求不同 temperature/top-k/top-p/stop/seed/最大 token/约束，不能只对 batch 统一处理；需每行 logits mask/归一化/采样/独立停止/输出/KV；向量化/设备/kernel 支持，随机性/可复现。

**Q8：流式解码/UTF-8/多字节/特殊 token 要注意什么？**
回答要点：token 不等字符/字节，多字节可能跨 token，增量解码需缓冲/不输出不完整 UTF-8；特殊 token/BOS/EOS/stop 不应输出；空格/换行/模板/解码器版本；增量与完整输出应一致。

**Q9：采样错误/不稳定性怎样测试？**
回答要点：固定/多种子/参数/输入测分布/输出/停止/格式/重复/随机性/错误；greedy 作为基线，采样温度边界（0/高）/top-k/p/约束/特殊；跨模型/版本/批/设备复现；人工/自动评分/安全。

**Q10：为什么采样策略是 serving 系统问题而不只是算法参数？**
回答要点：影响 GPU 计算/logits 处理/批/约束/输出长度/缓存/失败/重试/流式/审计/成本/质量；不同请求混合/全 batch 统一会降低/不合法；平台需 per-request 配置/权限/日志/默认/评估/回归。
