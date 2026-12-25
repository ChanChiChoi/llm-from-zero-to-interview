# 第 17 章：LLaMA、GPT、Mistral 风格架构对比

“GPT 用什么架构？”这句话少了一个关键条件：你问的是哪一版？GPT-3 论文公开了不少结构细节，GPT-4 的 2023 技术报告只披露有限信息，OpenAI 后来公开的 gpt-oss 又有 MoE、GQA 和局部/全局 attention。名字相近，不代表 block 相同。

读架构不是为了背品牌参数，而是为了回答工程问题：这个版本的历史状态大概怎样增长？每层能直接读到多远？配置里哪个数字只是上限，哪个是经过验证的使用范围？本章用公开版本练习这套判断。

## 17.1 先确认模型版本，再读结构

模型名只是查找线索。记录模型时，至少要同时记下模型 ID、版本或文件 revision、基础版还是指令微调版，以及使用的来源。论文、模型卡和代码配置各自能证明的事情不同。

看几个 GPT 相关的公开例子：

| 指定对象 | 公开来源能确认什么 | 不能据此推断什么 |
| --- | --- | --- |
| GPT-3 175B | 论文给出 96 层、96 个 attention heads、2048-token context，并说明层间使用 dense 与局部稀疏 attention | 不能把这些参数套到后来 GPT 产品模型 |
| GPT-4（2023 技术报告） | 报告称它是 Transformer-based、以预测下一个 token 预训练，能接收图像和文本输入 | 报告明确未披露内部架构和模型规模；缺失字段应记为未知 |
| gpt-oss-20b | 官方模型卡公开它是 24 层 MoE Transformer，64 个 query heads、8 个 KV heads，局部窗口与 dense attention 交替 | 这是 gpt-oss 的公开结构，不代表 GPT-4 或其他服务模型 |

对应来源是 [GPT-3 论文](https://arxiv.org/abs/2005.14165)、[GPT-4 2023 技术报告](https://cdn.openai.com/papers/gpt-4.pdf)和 [gpt-oss 官方模型卡](https://deploymentsafety.openai.com/gpt-oss/architecture)。报告不公开某项结构时，不要用模型表现、名称或相邻版本替它补答案。

同样的核验方法适用于 LLaMA 和 Mistral。后文所有数字都绑定在具体公开版本上，不把一个版本的字段扩展成整个家族的定义。

## 17.2 把 decoder block 看成一条重复的信息处理线

读一个 decoder-only 模型时，可以先用这条简化流程定位部件：

```text
token → 位置线索 → 注意力读取历史 → 前馈层变换表示 → 重复多层 → 预测下一个 token
```

真实 block 还会有残差连接、归一化和实现细节，顺序也可能变化。对工程选型，先认清这几类字段就能问出有用的问题：

| 配置位置 | 白话解释 | 可能影响什么 |
| --- | --- | --- |
| 位置机制，如 RoPE | 模型怎样得到 token 的顺序或距离线索 | 长序列位置处理和外推能力，需要结合训练与评测看 |
| 归一化，如 RMSNorm | 每层在什么位置规范化激活值 | 训练稳定性和具体实现，不直接告诉你模型质量 |
| Q heads 与 KV heads | 有多少组查询在读取历史；多少组历史表示被共享 | KV cache 的规模和读取量；实际速度仍要实测 |
| Attention 可见范围 | 当前层能直接读取全历史，还是只读附近窗口 | 远处信息的直接读取路径和缓存保留方式 |
| 前馈层，如 Dense FFN 或 MoE | 注意力之后怎样处理当前 token 的表示 | 参数存放、每 token 激活计算和服务调度方式 |

这张表是读模型卡的入口，不表示所有论文都提供了全部字段。归一化和注意力头的原理分别见[第六章](06-residual-layernorm-rmsnorm-prenorm与训练稳定性.md)和[第四章](04-mha-mqa-gqa-mla的演进与trade-off.md)；本章关注这些部件在具体版本里怎样对应到工程问题。

## 17.3 头数和可见范围，会改变历史读取路径

先看 Q heads 和 KV heads。Query head 可以理解成提出一种查询；KV head 提供可供读取的历史表示。它们的组织方式不同：

| 方式 | Query heads 怎样共享 KV | 直观取舍 |
| --- | --- | --- |
| MHA | 每个 query head 有自己的 KV head | 头之间保留独立 KV 表示，缓存较大 |
| GQA | 一组 query heads 共用一个 KV head | 减少 KV 表示数量，兼顾多组查询 |
| MQA | 所有 query heads 共用一个 KV head | KV 状态最少，但是否适合要看质量和实现 |

Llama 3 8B 和 Mistral 7B v0.1 都报告 32 个 query heads、8 个 KV heads。平均分组后，每 4 个 query heads 共用一组 KV。gpt-oss-20b 报告 64 个 query heads、8 个 KV heads，即每 8 个 query heads 共用一组 KV。GQA 论文把它作为 MHA 与 MQA 之间的方案，并在特定 uptraining 实验中报告了接近 MHA 的质量和接近 MQA 的速度。[GQA 原论文](https://arxiv.org/abs/2305.13245)

KV heads 较少通常意味着每个 token 要保存的 K/V 表示较少，但实际显存还受层数、head dimension、上下文长度、精度、batch 和缓存布局影响。仅凭“用了 GQA”不能承诺每个服务都更快；容量估算方法见[第十一章](11-kv-cache长上下文推理和显存增长问题.md)。

再看注意力的可见范围。全 attention 的位置可以直接读取允许范围内的历史；滑动窗口层只直接看附近一段。多层叠加后，较远的信息可能逐层传递过来，但“理论上能影响输出”不保证模型能准确回忆远处的原文。

| 公开版本 | 每层的可见范围 | 读数字时要留意 |
| --- | --- | --- |
| Mistral 7B v0.1 | 论文报告 sliding window 为 4096；32 层堆叠后，论文计算出约 131K 的理论信息传播范围 | 同一论文表格的 `context_len` 是 8192；理论传播范围不等于训练长度或可靠检索长度 |
| gpt-oss-20b | 官方模型卡说明 banded window 与全局 dense attention 交替，窗口带宽为 128；dense 层扩展至 131,072 | 128 是局部层带宽，不是模型总上下文；全局层是另一条读取路径 |
| Llama 3.1 | 官方模型卡列出 128K context length，并标出 GQA | 这个公开字段仍需和具体权重、runtime、长上下文任务评测一起看 |

Mistral 7B 的窗口机制、`context_len` 和理论传播范围来自[原论文](https://arxiv.org/abs/2310.06825)；Llama 3.1 的上下文长度和 GQA 来自[官方模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md)。

## 17.4 跟着一个固定配置读字段

打开固定 revision 的 Mistral 7B v0.1 `config.json`，会看到类似这些字段：

```json
{
  "hidden_act": "silu",
  "max_position_embeddings": 32768,
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-05,
  "rope_theta": 10000.0,
  "sliding_window": 4096
}
```

这份配置固定在 [Mistral-7B-v0.1 的 revision `93bc63f`](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/93bc63fc98d90b891e2ab513e1ebb7480424cec3/config.json)。可以先读成白话：32 层；每层 32 个 Q heads；8 个 KV heads 由查询头分组共享；每层直接看的滑动窗口为 4096；前馈激活为 SiLU；位置相关字段使用 RoPE。

这里有个很好的验收问题：`max_position_embeddings=32768`、`sliding_window=4096` 和论文表格里的 `context_len=8192` 不是同一个量。前者是配置字段，第二个是每层窗口，第三个是论文报告的上下文长度。Mistral 论文还讨论了层间理论传播范围约 131K；这也不是“模型已经在 131K 长度上训练并可靠找回信息”的证明。

同样地，Llama 3 论文给出 8B 版本 32 层、32 个 attention heads、8 个 KV heads、SwiGLU 和 RoPE 基频 500,000；Llama 3.1 模型卡则列出 128K context length。论文和模型卡是不同来源，要在笔记里写清楚每个数字对应哪个版本、哪个字段。[Llama 3 技术报告](https://arxiv.org/abs/2407.21783)

## 17.5 把结构字段变成上线前的检查项

如果团队正在为长对话服务选模型，可以按下面顺序检查，而不是只看架构名称：

1. **锁定权重。**记录模型 ID、revision、基础版或指令版、tokenizer 和 runtime 版本。
2. **核对配置与实现。**把层数、Q/KV heads、窗口、位置字段、Dense/MoE 前馈层从模型卡或固定配置中摘出来；确认 serving runtime 真的按这些字段执行。
3. **估算缓存。**用层数、KV heads、head dimension、精度、上下文长度和并发量估算 KV cache，再用实际运行值核对。
4. **测历史读取。**把同一事实放在短、中、长 prompt 的不同位置，测引用准确率；局部窗口或理论传播范围不能替代这项测试。
5. **测服务表现。**用真实请求长度和并发量对比 TTFT、后续 token 间隔、吞吐、尾延迟和显存；结构差异只提供测试假设，不直接给出性能结论。
6. **标记未知项。**来源没有公开的字段就留空，不能从模型家族名、benchmark 分数或其他版本补齐。

对推理工程师来说，配置表的价值在于形成可验证的假设：KV heads 可能改变缓存预算；滑动窗口改变单层直接读取范围；MoE 影响权重存放和每 token 计算。真正的业务选择还要看质量、容量、延迟、硬件和 runtime 版本。

## 17.6 面试时，先讲来源，再讲工程影响

面试官问“LLaMA、GPT 和 Mistral 分别是什么架构”，可以这样回答：

> 我会先问具体版本，因为家族名不能确定 block。然后看论文、模型卡和固定 revision 的配置，确认注意力头、KV 头、可见窗口、位置机制和前馈层。例如 Mistral 7B v0.1 的论文报告 32 个 Q heads、8 个 KV heads 和 4096 窗口；GPT-4 的 2023 技术报告没有披露这些内部配置；gpt-oss-20b 的官方卡则明确公开了 MoE、GQA 和局部/全局注意力。最后我会把字段转换成缓存和长历史回查的测试假设，并在目标 runtime 与请求负载下验证，不会从架构名字直接推断质量或速度。

这种答法包含三个企业项目需要的能力：能找到确切来源；能说明结构字段可能影响哪里；能把尚未验证的推断转成测试。各部件机制见本册[第四章](04-mha-mqa-gqa-mla的演进与trade-off.md)、[第六章](06-residual-layernorm-rmsnorm-prenorm与训练稳定性.md)、[第七章](07-position-encoding总览-sinusoidal-learned-relative-rope-alibi.md)、[第十一章](11-kv-cache长上下文推理和显存增长问题.md)、[第十八章](18-RoPE与长上下文位置外推.md)、[第二十一章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)和[第二十二章](22-Dense与MoE训练服务trade-off.md)。

## 本章面试题

**Q1：比较 LLaMA、GPT、Mistral 风格架构前要先固定什么？**
回答要点：模型版本、参数规模、配置字段（层数、hidden、head、KV head、FFN、位置、上下文）、训练数据和 token、后训练阶段、推理配置及评测任务。名称相同不代表结构相同。

**Q2：LLaMA 风格相比原始 Transformer 有哪些常见改造？**
回答要点：包括 Pre-Norm/RMSNorm、SwiGLU FFN、RoPE、causal decoder-only 和 GQA 等（具体版本不同）。这些改动分别作用于归一化、FFN、位置和 KV 结构，不能混成一个标签。

**Q3：头数和可见范围怎样改变历史读取路径？**
回答要点：query head 数、KV head 数和每头维度决定注意力子空间及缓存；上下文窗口、mask 和位置编码决定能读多远。头多不自动等于长上下文更强，需看训练和任务。

**Q4：配置字段怎样转成上线检查项？**
回答要点：把层数/维度/头数/FFN/位置/上下文/精度转成显存、KV 预算、吞吐、kernel 和版本兼容检查；核对 tokenizer、模板和最大长度，不把字段当性能保证。

**Q5：GQA 与 MQA 在配置中怎看？**
回答要点：看 query head 数、KV head 数及分组；若 KV head 少于 query head，说明存在共享/分组。还需确认模型是否为 MLA 等压缩表示，不能只看 head 字段。

**Q6：为什么 LLaMA 系列不是一套固定架构？**
回答要点：不同代/版本在位置编码、上下文长度、GQA、数据、训练和后训练上持续变化；模型食谱和开源权重也不断调整。引用时应固定具体 checkpoint 和模型卡。

**Q7：GPT 风格的 decoder-only 与 LLaMA 风格区别在哪？**
回答要点：主要体现在归一化放置、激活、位置编码、偏置、并行层、GQA 和训练配置等细节；它们都是 decoder-only 自回归家族。需要逐字段核对，不能按公司名推断。

**Q8：Mistral 强调的 GQA 和滑动窗口改变了什么？**
回答要点：GQA 减少 KV 缓存；滑动窗口限制每层可见的最近 token 数，降低长序列成本但让远距离信息依赖层间传播或其他路径。质量取决于训练和任务。

**Q9：为什么相同参数量模型性能可能差很多？**
回答要点：数据质量与配比、训练 token 数、优化器/精度、超参、模型细节和后训练都会影响；架构只是其中一部分，不能从参数表推出能力。

**Q10：架构对比报告应包括哪些内容？**
回答要点：版本/配置、训练与数据条件、评测任务和预算、质量/成本/延迟、失败切片和证据边界；给出变量控制或消融，避免把多项同时变化归因给一个组件。
