# 第 9 章：实现 KV Cache 的最小版本 章节大纲

## 本章中心思想

一个服务收到 prompt 后，模型先处理整段输入，再一个 token 接一个 token 地生成。如果每次生成新 token 时都把整段历史重新送进模型，前面的内容就会反复计算。

## 小节中心思想与知识范围

## 9.0 本讲范围与资料

中心思想：本章从单请求、无 padding 的 decoder-only 生成开始，说明 KV Cache 保存什么、prefill 如何建立状态、decode 如何带着状态继续运行，并给出一个按 Hugging Face Transformers v4.57.1 `DynamicCache` 接口写的最小循环。

## 9.1 naive loop 的重复计算

中心思想：在上一章的简单循环中，每轮都把目前生成的完整 token 序列交给模型。假设 prompt 有 4 个 token，接下来要生成 `y₁`、`y₂`、`y₃`：

## 9.2 KV Cache 保存了什么

中心思想：自注意力层会把每个 token 的表示投影成 query、key、value。生成新 token 时，新 token 的 query 要和当前上下文中所有可见 key 计算注意力，再按注意力权重汇总对应的 value。

## 9.3 Prefill 和 Decode 中的 cache

中心思想：第一次处理 prompt 叫 prefill。模型一次读取整段 prompt，计算各层的 K/V，并用最后位置的 logits 预测第一个新 token。

## 9.4 Hugging Face 中的 past_key_values

中心思想：Transformers 的模型 forward 通常用 `use_cache=True` 请求 cache，并把 cache 作为 `past_key_values` 输入和输出。

## 9.5 修改 ModelWrapper

中心思想：先把模型调用拆成 `prefill` 和 `decode_one`。这里限定 batch size 为 1、prompt 未 padding，并假设所用模型遵循 v4.57.1 文档的 `DynamicCache`/`cache_position` 调用方式。

## 9.6 带 KV Cache 的 generate loop

中心思想：有了 wrapper 后，循环中只保留“采样、追加、必要时做下一次 decode”三步。假设 `tokenizer_wrapper.encode(prompt)` 返回形状为 `[1, prompt_len]`、位于模型输入设备上的 `torch.LongTensor`；`sampler.sample()` 使用第八章的二维 logits 接口，并返回 `[1, 1]` 的 t…

## 9.7 更清晰的 prefill/decode 写法

中心思想：把两种调用写成明确接口后，后续 scheduler 可以区分“新请求要处理整段 prompt”和“已有请求只处理新 token”。接口上要让 cache、mask 和 cache position 随请求一起移动：

## 9.8 cache 的显存公式

中心思想：KV Cache 会随上下文 token 数增长。对每层使用相同 KV head 数、head dimension 和数据类型的常见 dense attention，单个请求的 K/V 数据量可按下面方式估算：

## 9.9 为什么 cache 会影响并发

中心思想：KV Cache 会占用 GPU 显存，因此同一张卡能同时容纳多少请求，受活跃请求的上下文长度和输出长度影响。一个只生成几十 token 的短请求，与一个带长上下文、持续生成较长答案的请求，cache 占用并不相同。

## 9.10 attention_mask 和 position_ids

中心思想：自定义生成循环必须持续维护模型用来解释输入位置的信息。

## 9.11 cache 和输出一致性

中心思想：在相同模型和输入下，带 cache 与不带 cache 的路径表达的是同一套自回归计算；正确实现时，两边对应位置的 logits 应在目标数值精度的容差内接近。

## 9.12 这个版本还缺什么

中心思想：本章使用的是易理解的单请求 `DynamicCache` 路径。它展示状态如何增长，但没有针对高并发服务做内存布局和调度优化。比如动态拼接 K/V 的简单实现可能为增长后的张量重新分配/复制；生产实现可采用预分配、分块或专用 kernel，具体取舍取决于框架和硬件。

## 9.13 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 9.14 面试追问

中心思想：面试官问“KV Cache 为什么能加速 decode”，可以沿一轮请求回答：prefill 对 prompt 计算各层的 K/V；预测下一个 token 时，新 query 仍会读取历史 K/V；下轮只把新 token 送进模型，并把它新算出的 K/V 追加到 cache。

## 9.15 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 9.16 本章小结

中心思想：KV Cache 把每层历史 token 的 K/V 保存下来。prefill 输入完整 prompt 并建立 cache；decode 输入尚未处理的新 token，读取历史 cache，再追加本轮的 K/V。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
