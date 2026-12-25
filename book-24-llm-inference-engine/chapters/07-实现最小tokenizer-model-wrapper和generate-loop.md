# 第 7 章：实现最小 tokenizer、model wrapper 和 generate loop

从这一章开始，我们动手搭一条最小的生成链路。先不做服务端，也不做并发；我们只追踪一件事：把一段输入文本送进模型，拿到下一个 token，再把它接回输入，直到生成结束。

这件事看起来只有几行代码，但每一行都对应真实推理系统中的一个职责：文本怎样变成模型输入、模型输出的分数是什么意思、选择哪个 token、什么条件下停止、最后怎样只返回新生成的内容。把这条链路看懂，后面才容易理解 KV Cache、batch 和 scheduler 在改进什么。

本章使用单条、普通文本 prompt 的教学示例。我们会加载 tokenizer 和小型因果语言模型，写一个 greedy generate loop，并沿着一次请求看张量形状怎样变化。示例不带 KV Cache，不处理聊天模板或多请求；这些边界会在后续章节逐步扩展。

## 7.0 本讲范围与资料

本章要从模型输出和代码执行路径理解生成，不是要重新实现 Transformer，也不是要复刻生产引擎。示例分成三个部件：

- TokenizerWrapper：把文本编码成 token ID，并把 token ID 解码回文本。
- ModelWrapper：把模型的具体调用方式收在一个接口里。
- GenerateLoop：不断调用模型、选出下一个 token、追加 token，并判断是否结束。

Hugging Face 文档用于核对 tokenizer 输入输出、因果语言模型 logits 的形状、生成长度参数，以及 PyTorch 的 eval/inference mode 区别。minGPT 的小型实现提供了一个可阅读的逐 token 生成样例，帮助观察如何取最后位置的 logits 并追加 token；它是教学代码，不是 Transformers 的接口规范。[Tokenizer 文档](https://huggingface.co/docs/transformers/main_classes/tokenizer)、[CausalLM 模型输出](https://huggingface.co/docs/transformers/main_classes/output)、[Generation 文档](https://huggingface.co/docs/transformers/main_classes/text_generation)、[PyTorch inference mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)、[minGPT 生成实现](https://github.com/karpathy/minGPT/blob/master/mingpt/model.py)

本章的完整示例假设一次只处理一条未 padding 的输入，模型能放在一张设备上，且 tokenizer 提供单个 EOS token ID。它没有 KV Cache，所以每轮都会把已有完整序列重新送进模型。这是为了显露执行步骤，不能拿来代表真实 serving engine 的速度。

7.3–7.7 中的代码块是解释单个步骤的片段，依赖前后文，不是独立脚本；它们与 7.12 的完整程序均为静态审阅、未运行。完整示例也没有经过本地模型下载或生成验证。

## 7.1 本章目标

读完本章，你应该能做到：

1. 说明 tokenizer 在模型输入和用户文本之间做了什么。
2. 读懂 input_ids 和 logits 的形状。
3. 解释为什么生成下一个 token 时看 logits 的最后一个位置。
4. 写出 greedy 选择、token 追加和 EOS/长度停止条件。
5. 说明 model.eval() 与 torch.inference_mode() 分别处理什么。
6. 沿一轮循环指出输入序列增长了多少，以及不使用 KV Cache 会重复做什么工作。
7. 说清楚这个 demo 离多请求线上服务还缺少哪些组件。

目标不是背 API 名字。拿到一段生成代码时，你应该能回答：prompt 在哪里进入、每轮 forward 吃什么、模型返回什么、最终向用户返回的是 prompt 还是新生成的答案。

## 7.2 最小组件拆分

先把一次请求经过的步骤排成表，再看代码：

| 步骤 | 输入 | 做什么 | 输出 |
| --- | --- | --- | --- |
| 编码 | 一段 prompt 文本 | 按指定模型的 tokenizer 切分并映射为整数 ID | input_ids |
| 模型前向 | 当前完整 token 序列 | 根据已有上下文计算每个位置对词表的预测分数 | logits |
| 选择下一个 token | 最后一个位置的分数 | 教学版先选分数最高的 ID | 一个 next_token_id |
| 追加与停止判断 | 当前序列、新 ID、EOS 和上限 | 把新 ID 接到序列末尾，检查是否结束 | 更新后的序列或停止 |
| 解码 | 新生成的 token ID | 转成可读文本并去掉控制用特殊 token | 返回给调用者的答案 |

TokenizerWrapper 负责文本和 token ID；ModelWrapper 负责调用模型并给出 logits；GenerateLoop 负责重复执行和控制停止。它们拆开以后，后续章节就可以只替换某一段：第 8 章替换 token 选择，第 9 章修改模型调用以支持 KV Cache，第 10–11 章再扩展 batch。

## 7.3 TokenizerWrapper

模型不直接读取“请解释这个报错”这样的字符串。tokenizer 会按照模型自己的词表和切分规则，把字符串变成一串整数。例如一个词可能对应一个 token，也可能拆成多个子词、字节片段或符号。不要手工假设 token 一定等于词。

最小 wrapper 可以这样写：

```python
class TokenizerWrapper:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

    def encode(self, text):
        return self.tokenizer(text, return_tensors="pt").input_ids

    def decode(self, token_ids):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )
```

这段代码做两件明确的事：encode 返回 PyTorch tensor，方便直接交给模型；decode 把 token ID 转回文本，并跳过 EOS 等特殊控制 token。tokenizer 文档允许按配置添加特殊 token，也允许设置 padding、truncation 和返回 tensor 的类型；本章是单条、未 padding 的输入，所以暂时不展开这些选项。[Hugging Face Tokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer)

聊天模型还有一个容易被忽略的前置：很多模型希望收到按自己的 chat template 格式整理好的消息，而不是把角色名和对话随意拼成字符串。本章只用普通文本模型演示 generate loop；接入聊天模型前，需要先按该模型的 tokenizer/template 契约构造输入，并重新核对 special tokens 和 EOS。

## 7.4 ModelWrapper

模型 wrapper 的目的不是增加一层“高级算法”，而是把设备、评估状态和前向调用放到一个清楚的位置。循环只需要知道：给它一串 ID，它返回 logits。

```python
import torch

class ModelWrapper:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def forward(self, input_ids):
        input_ids = input_ids.to(self.device)
        outputs = self.model(input_ids=input_ids, use_cache=False)
        return outputs.logits
```

这里有两个不同的设置：

- model.eval() 把模块切换到评估状态。像 Dropout 这类模块可能会依据训练/评估状态改变行为。
- torch.inference_mode() 关闭这段前向计算的 autograd 跟踪，减少推理中不需要的梯度相关工作。

只调用 inference_mode() 不会自动把模型切到 eval；PyTorch 文档明确把两者视为相互独立的机制。[PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)、[PyTorch inference mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)

wrapper 还负责把输入移到模型设备。这个 demo 假设整个小模型都放在同一设备上；大模型的设备映射、分片和多 GPU 执行不在本章范围内。

## 7.5 Logits 是什么

模型 forward 不会直接返回“建议检查空指针”。它先返回一张分数表：对序列中的每个位置，模型都给词表里的候选 token 一个分数。这个分数叫 logits，是 softmax 归一化前的预测分数，不是概率本身。

Hugging Face 的因果语言模型输出把 logits 形状定义为 batch、sequence、vocabulary 三个维度。对本章单条请求，可以这样读：

| 维度 | 在本章表示什么 |
| --- | --- |
| batch | 同一次送进模型的序列条数；本章固定为 1 |
| sequence | 当前 prompt 加上已生成 token 的位置数 |
| vocabulary | tokenizer 词表中的候选 token 数 |

假设当前输入长度为 T，词表大小为 V，单请求 forward 的 logits 形状就是 [1, T, V]。模型在每个位置都给出候选分数；而生成循环只需要知道“整个当前上下文之后，下一个 token 选什么”，所以取最后一个位置：

```python
next_token_logits = logits[:, -1, :]
```

此时形状从 [1, T, V] 变成 [1, V]。这不是把前面的分数都丢掉了；对于当前这一步的下一 token 选择，最后位置就是对应的预测位置。[CausalLM 模型输出](https://huggingface.co/docs/transformers/main_classes/output)

## 7.6 最简单的 greedy 选择

先用最容易检查的规则：从最后一个位置的候选分数中，选分数最高的那个 token ID。这个方法叫 greedy decoding。

```python
def greedy_select(logits):
    next_token_logits = logits[:, -1, :]
    return torch.argmax(next_token_logits, dim=-1, keepdim=True)
```

返回值形状是 [batch, 1]；在本章单请求情形下就是 [1, 1]，恰好可以追加到当前序列右侧。

greedy 的好处是步骤少；给定同一组 logits，它会固定选择最高分，不额外抽随机数，适合先把执行路径读懂。模型分数仍可能受运行环境和数值精度影响。greedy 不负责让回答更正确，也不保证语言多样；下一章会讨论采样方式和生成参数。本章先不把选择逻辑与停止逻辑混在一起。

## 7.7 最小 generate loop

把请求放到时间线上看，第一轮使用完整 prompt，拿到下一个 token；第二轮输入 prompt 加上第一轮生成的 token；第三轮再多带上第二个 token。一次循环完成四件事：forward、取最后位置分数、选择 ID、追加 ID。

先看循环本身：

```python
def generate(tokenizer_wrapper, model_wrapper, prompt, max_new_tokens=32):
    input_ids = tokenizer_wrapper.encode(prompt)
    input_ids = input_ids.to(model_wrapper.device)
    prompt_length = input_ids.shape[-1]
    generated_ids = input_ids

    for _ in range(max_new_tokens):
        logits = model_wrapper.forward(generated_ids)
        next_token_id = greedy_select(logits)
        generated_ids = torch.cat(
            (generated_ids, next_token_id),
            dim=-1,
        )

        if next_token_id.item() == tokenizer_wrapper.eos_token_id:
            break

    new_token_ids = generated_ids[0, prompt_length:].tolist()
    return tokenizer_wrapper.decode(new_token_ids)
```

prompt_length 用来记住原始输入有多长。循环里的 generated_ids 同时保存 prompt 和已经生成的结果；最终切片只取 prompt 后面的部分，避免把用户输入又当成模型答案返回。

可以把前三轮的输入看成这样：

| 轮次 | 送入模型的内容 | 选择后追加什么 |
| --- | --- | --- |
| 第 1 轮 | 原始 prompt | 第 1 个新 token |
| 第 2 轮 | 原始 prompt + 第 1 个新 token | 第 2 个新 token |
| 第 3 轮 | 原始 prompt + 前 2 个新 token | 第 3 个新 token |

这几行就构成最小生成循环。它还没有模型服务的请求队列、多个用户之间的调度、KV Cache、HTTP 接口或流式响应。

## 7.8 更合理的设备处理

输入 token 和模型参数必须在能一起计算的设备上。上面的代码在进入循环前把 prompt 移到模型设备，生成出来的 token 也留在同一设备上；这样 torch.cat() 不会每轮先把 ID 拷回 CPU，再拷回 GPU。

循环结束后，代码只把最终新增 token ID 转成 Python 列表，交给 tokenizer 解码。这里还有一个为了教学清楚保留的开销：next_token_id.item() 每轮都把一个标量取到 CPU，可能造成 GPU 同步。后续批处理和高性能实现会采用更合适的停止判断，不应把这段单请求代码直接当成性能模板。

模型加载也和设备放置有关。示例将整个小模型移动到一个 device；多 GPU 切分、自动设备映射、量化和 CPU offload 会改变模型加载与输入放置方式，属于另一层实现问题。不要从这个最小 wrapper 推断大模型只需调用一次 model.to("cuda")。

## 7.9 停止条件

如果循环只会追加 token，却没有结束条件，它就会一直生成。本章先保留两个最小条件：

1. 达到 max_new_tokens：即使模型没有产生 EOS，也在指定数量的新 token 后结束。
2. 生成 eos_token_id：模型发出它的结束标记后，停止继续 forward。

max_new_tokens 只限制新输出，不把 prompt 长度算进去；它与限制 prompt 加输出总长度的 max_length 不是同一个口径。Transformers 文档建议使用 max_new_tokens 明确控制新生成长度。[Transformers Generation](https://huggingface.co/docs/transformers/main_classes/text_generation)

本章只处理一个 EOS ID。真实服务还可能需要 stop strings、多种结束 token、请求超时、客户端取消、安全策略中止和引擎错误。做 batch 时还必须分别记录每条序列是否完成，不能因为一个请求 EOS 就结束整个 batch；这些状态在本章的单请求 loop 中先不实现。

## 7.10 为什么这个版本很慢

每轮都把完整序列送进模型，意味着模型会再次处理之前已经出现过的 token。用一个很小的例子看得更清楚：prompt 有 4 个 token，接下来要生成 3 个 token。

| forward 轮次 | 输入长度 | 其中已经出现过的历史 token |
| --- | ---: | ---: |
| 第 1 轮 | 4 | 4 |
| 第 2 轮 | 5 | 4 |
| 第 3 轮 | 6 | 5 |

本章的 loop 是为了直观演示，不使用 KV Cache；每轮计算都从完整前缀开始。代码显式传入 use_cache=False，避免模型额外返回本章不会复用的 cache。请求越长、生成步数越多，重复工作越明显。这正是下一章加入 KV Cache 时要解决的问题：保留历史计算状态，让后续 Decode 复用它，而不是每轮重新计算全部历史。[Hugging Face CausalLM 模型输出](https://huggingface.co/docs/transformers/main_classes/output)

不要把上表的 token 数直接换算成某个延迟倍数。真实执行还受模型结构、硬件、attention 实现和 batch 影响；本章只能说明重复输入历史这一机制。

## 7.11 和 Transformers generate 的关系

model.generate() 是 Transformers 提供的高层生成入口。它会根据配置组合停止条件、greedy 或采样、logits 处理、缓存及其他生成能力。我们的 loop 只保留了其中一条窄路径：单请求、greedy、EOS 或新 token 上限、无 KV Cache。

如果要和高层接口对照，至少要把模型、tokenizer、输入文本、greedy 配置、EOS 和新 token 上限对齐；要观察本章的“每轮重算完整输入”，还要关闭高层接口的 cache。高层接口的默认生成配置可能包含模型自己的配置，不能仅凭“都是 greedy”就假定执行细节完全相同。

Transformers 的 Generation 文档说明了生成参数和 max_new_tokens 的定义；minGPT 的代码则给了一个小型模型里逐轮 forward、取末位置 logits、追加 token 的教学例子。前者是高层库 API，后者是实现样例，本章代码是为了学习请求状态而写的教学骨架。[Transformers Generation](https://huggingface.co/docs/transformers/main_classes/text_generation)、[minGPT 生成实现](https://github.com/karpathy/minGPT/blob/master/mingpt/model.py)

把 generate() 当黑盒调用在应用开发里完全合理；但学习 serving engine 时，还要知道里面至少有模型调用、logits 选择、token 追加、停止判断和序列状态更新。后面的 KV Cache 和 batch 章节会沿着这些位置继续改造。

## 7.12 最小代码骨架

下面把 wrapper 和循环合在一个文件里。代码保持单请求和普通文本输入，不使用 chat template、KV Cache、batch 或 streaming。

> 代码状态：静态审阅，未运行。需要 PyTorch、Transformers，以及本地可用或可下载的 GPT-2 tokenizer 和模型文件；CPU 可以运行但通常更慢。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TokenizerWrapper:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

    def encode(self, text):
        return self.tokenizer(text, return_tensors="pt").input_ids

    def decode(self, token_ids):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )


class ModelWrapper:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def forward(self, input_ids):
        input_ids = input_ids.to(self.device)
        outputs = self.model(input_ids=input_ids, use_cache=False)
        return outputs.logits


def greedy_select(logits):
    next_token_logits = logits[:, -1, :]
    return torch.argmax(next_token_logits, dim=-1, keepdim=True)


def generate(tokenizer_wrapper, model_wrapper, prompt, max_new_tokens=32):
    input_ids = tokenizer_wrapper.encode(prompt)
    input_ids = input_ids.to(model_wrapper.device)
    prompt_length = input_ids.shape[-1]
    generated_ids = input_ids

    for _ in range(max_new_tokens):
        logits = model_wrapper.forward(generated_ids)
        next_token_id = greedy_select(logits)
        generated_ids = torch.cat(
            (generated_ids, next_token_id),
            dim=-1,
        )

        if next_token_id.item() == tokenizer_wrapper.eos_token_id:
            break

    new_token_ids = generated_ids[0, prompt_length:].tolist()
    return tokenizer_wrapper.decode(new_token_ids)


model_name = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer_wrapper = TokenizerWrapper(tokenizer)
model_wrapper = ModelWrapper(model, device=device)

answer = generate(
    tokenizer_wrapper,
    model_wrapper,
    prompt="LLM inference is",
    max_new_tokens=32,
)
print(answer)
```

逐段读这份骨架：

1. AutoTokenizer 把 prompt 变成 input_ids，并提供最后的文本解码。
2. AutoModelForCausalLM 加载因果语言模型；示例选小型 GPT-2 作为入口。
3. ModelWrapper.forward() 把 ID 放到同一设备，并返回模型给出的 logits。
4. greedy_select() 只看末位置 logits，选出一个 token ID。
5. generate() 反复追加 token，命中 EOS 或到达上限后，只解码 prompt 之后的新 token。

这段代码应当配合具体依赖版本和模型文件检查。这里没有运行它，也没有测量输出质量、速度或显存；它说明接口怎样连接，不是生产系统实现。

## 7.13 这个骨架如何升级

后续章节会沿着本章已经看见的接口逐步增加能力：

- 第 8 章替换 greedy_select()，加入 temperature、top-k 和 top-p。
- 第 9 章改造 ModelWrapper.forward() 与循环状态，复用 KV Cache。
- 第 10–11 章让输入和输出能同时表示多个请求，并处理每条请求各自的结束状态。
- 第 12 章引入等待队列和 scheduler，决定本轮执行谁。
- 第 13 章不再等整段文本完成后才返回，而是持续输出结果。
- 第 14 章增加 HTTP API 和请求错误边界。
- 第 15 章测量首 token、生成节奏、吞吐和显存。

这些升级不是把所有能力塞进 generate() 函数。每一步都要回答：新增状态由谁持有、谁更新、何时释放、怎样观察错误。

## 7.14 常见误区

**误区一：会调用 model.generate() 就等于理解了生成循环。**

应用开发时直接调用高层 API 没问题；读 engine 时还要会跟踪 forward、logits、选择、追加和停止状态。

**误区二：logits 就是概率。**

logits 是 softmax 前的分数。greedy 直接比较分数即可；如果要按概率随机采样，下一章再引入概率分布和采样参数。

**误区三：生成结果应该包含 prompt。**

内部循环通常需要保存 prompt 和所有生成 token；给调用者返回什么是另一件事。本章用 prompt 长度切片，只解码新生成部分。

**误区四：EOS 是唯一的停止条件。**

模型可能一直不产生 EOS，所以还要限制新 token 数。线上系统还要处理取消、超时、多个 stop token 和错误结束。

**误区五：eval() 和 inference_mode() 是同一个开关。**

eval 改变模型模块的评估行为；inference mode 控制 autograd 跟踪。通常推理时两者都要按场景设置。

**误区六：这个 loop 可以直接拿来做聊天服务。**

聊天模型可能需要特定模板；线上服务还需要队列、缓存、并发、流式协议、取消和资源回收。本章没有承诺这些能力。

## 7.15 面试追问

**1. 最小 generate loop 包含哪些步骤？**

回答顺序：编码 prompt、模型 forward、取最后位置 logits、选择 token、追加到序列、检查停止条件、只解码新生成部分。

**2. logits 的形状是什么，为什么只取最后一个位置？**

因果语言模型输出通常有 batch、sequence、vocabulary 三个维度。每个位置都输出词表分数；当前一步只需要整个已有前缀之后的下一 token 分数。

**3. greedy decoding 做什么？**

从最后位置的分数中选择最大的 token ID。实现简单、便于排查，但不代表输出一定正确或多样。

**4. 为什么 naive loop 慢？**

因为每轮都把完整已生成序列送回模型，历史 token 会重复参与计算；下一章的 KV Cache 会保存可复用状态。

**5. eval() 和 inference_mode() 有什么区别？**

eval 切换模型中与训练/评估状态有关的模块行为；inference mode 关闭 autograd 跟踪。二者互不替代。

**6. max_new_tokens 和 max_length 有什么区别？**

前者限制新增 token，不计 prompt；后者传统定义通常把输入和输出总长度一起考虑。对接口和评测必须写清使用哪一个。

**7. 生产聊天服务还缺什么？**

根据本册后续内容说明模板、输入校验、KV Cache、批处理、调度、streaming、HTTP 错误、超时/取消和监控；也要说明这些状态怎样清理。

## 7.16 小练习

**练习一：跟一轮形状。**

让程序在每轮打印当前输入形状和 logits 形状。回答：prompt 长度是 P 时，第一轮输出 logits 的 sequence 长度是多少？追加一个 token 后，下一轮会变成多少？

完成信号：能指出本章单请求输入形状是 [1, P]，logits 形状是 [1, P, V]；追加后序列长度增加一个。

**练习二：确认返回的是新文本。**

把 prompt 改成一段容易识别的文本，分别设置 max_new_tokens=1 和 max_new_tokens=8。检查打印结果是否重复带上 prompt。

完成信号：能指出切片从 prompt_length 开始，只把新增 ID 交给 decode；输出内容由当前模型决定，不预设精确句子。

**练习三：画出无 cache 的输入长度。**

假设 prompt 有 4 个 token，最多生成 3 个 token。把每次 forward 的输入长度写出来，并指出哪些历史 token 被重复送入。

完成信号：写出 4、5、6，并解释本章没有 KV Cache，因此每轮都重新传完整序列。

**练习四：和高层 generate 对照。**

在相同模型与 tokenizer 下设置同一 prompt、greedy 解码、同一 EOS 与新 token 上限；观察高层接口的返回里怎样区分 prompt 和新增 token。再说明若要对照本章无 cache 路径，需关注什么配置。

完成信号：能说出模型配置、停止条件、输出切片要匹配；高层接口可能默认使用 cache，因此需要明确比较目标。

## 7.17 本章小结

本章沿着一次单请求把生成过程拆开：

- tokenizer 把文本变成模型对应的 token ID；不同模型的词表和特殊 token 规则不同。
- 因果语言模型返回每个位置对词表的 logits；当前生成步骤使用最后位置的分数。
- greedy 选择最大分数对应的 token ID，循环把它接到已有序列末尾。
- EOS 和 max_new_tokens 控制这个教学循环何时结束；返回时只解码 prompt 后面新生成的 token。
- eval() 与 inference_mode() 处理不同问题。
- 这份代码每轮重算完整序列，未支持 KV Cache、batch、streaming 或服务端调度。

下一章会替换 greedy 选择，讲解 temperature、top-k、top-p 如何改变候选 token 的选择方式。

## 本章面试题

**Q1：实现最小 tokenizer、model wrapper 和 generate loop 各负责什么？**
回答要点：tokenizer 负责文本↔token/特殊 token/模板/长度；model wrapper 封装模型加载/设备/dtype/前向/logits/位置/批/精度；generate loop 负责上下文/迭代/停止/采样/输出/KV 接入/异常；边界清楚才能替换实现/测正确性。

**Q2：为什么 wrapper 要固定模型/权重/设备/精度/配置？**
回答要点：同一代码/输入在不同权重/精度/设备/配置/位置/模板下输出/资源/数值不同；不固定无法复现/比较/定位 bug。记录 model ID/revision/dtype/device/tokenizer/上下文/随机性/环境。

**Q3：最小 generate loop 的停止条件有哪些？**
回答要点：EOS/自定义 stop token/stop string/max new tokens/最大总上下文/用户取消/超时/错误/工具/结束标记；处理截断/部分输出/停止串跨 token/流式/长度；停止后释放状态/正确 finish reason/usage。

**Q4：Tokenization 的常见坑有哪些？**
回答要点：特殊 token/模板/BOS/EOS/PAD、截断/超长、多语言/空格/编码、tokenizer 与模型版本不匹配、stop/token 边界、解码/编码往返、padding/side/批处理；可能错位/截断/重复/空输出，需测试/版本/校验。

**Q5：Logits 到采样/输出的接口如何设计？**
回答要点：模型返回 logits [batch,vocab]/位置/状态；支持 temperature/top-k/top-p/seed/禁止 token/约束/停止；采样需设备/精度/数值稳定、mask/重复/缓存/流式；输出 token 立即 decode 可能 UTF-8 多字节不完整，需增量解码缓冲。

**Q6：最小 loop 怎样处理上下文长度超限？**
回答要点：token 计数/模型最大位置/输出预留/模板/特殊 token；超限明确拒绝/截断策略/提示/错误，不能静默截断关键内容或越界位置；上下文长度/位置/KV/显存一起检查；长上下文可分块/滑动/摘要但需说明。

**Q7：为什么最小实现要处理批和单请求的差异？**
回答要点：单请求 batch=1/无 padding；批需 padding/mask/attention/位置/变长输入输出/padding 的 logits 丢弃/KV 对齐/调度/停止独立；最小实现先单请求再批可以隔离错误，但最终接口需可扩展 batch。

**Q8：模型加载/设备/显存异常怎样暴露？**
回答要点：检查权重/文件/配置/架构/精度/设备/驱动/显存/错误/加载日志；失败应明确错误（OOM/不支持 dtype/缺文件/版本不匹配/权限）而非空输出；加载/推理分阶段测试/健康。

**Q9：最小框架如何做离线测试/对照？**
回答要点：固定输入/prompt/参数/seed/模型，输出日志/对比参考实现/人工验收；覆盖特殊 token/空/长/多字节/停止/超时；保存环境/版本/预期，测试生成正确性和资源基线，再升级。

**Q10：为什么最小 generate loop 不等于 serving？**
回答要点：缺并发/队列/调度/动态批/KV 共享/流式协议/HTTP/鉴权/限流/错误/重试/监控/容量/部署/多模型；generate loop 只单请求模型执行骨架，服务化需后续章节能力。
