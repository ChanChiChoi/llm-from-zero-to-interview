# 第 7 章 实现最小 tokenizer、model wrapper 和 generate loop

## 中心思想与范围

本章实现不带 KV cache 的教学级单请求生成链路，将 tokenizer、model wrapper、logits 选择、停止条件和文本解码串联起来，并说明这条链路与 Transformers 高层 generate 接口的职责差异。

## 结构与知识范围

### 7.0 本讲范围与资料

本节界定本章的学习范围与责任边界：实现不带 KV cache 的教学级单请求生成链路，将 tokenizer、model wrapper、logits 选择、停止条件和文本解码串联起来，并说明这条链路与 Transformers 高层 generate 接口的职责差异。

### 7.1 本章目标

本节列出本章的可检验目标，涵盖：加载 tokenizer；加载模型；把 prompt 转成 token ids；调用模型得到 logits；从 logits 里选出下一个 token。

### 7.2 最小组件拆分

本节按 tokenizer、model wrapper 和 generate loop 划分最小推理框架，明确文本编码、模型 forward、token 选择与迭代之间的接口责任，为后续逐步实现建立模块边界。

### 7.3 TokenizerWrapper

Tokenizer 的职责是文本和 token 之间互转。

### 7.4 ModelWrapper

ModelWrapper 的职责是隐藏具体模型调用细节，对外提供统一 forward 接口。

### 7.5 Logits 是什么

模型 forward 的输出不是直接文本，而是 logits。

### 7.6 最简单的 greedy 选择

本章先用 greedy decoding，也就是每次选择分数最高的 token。

### 7.7 最小 generate loop

注意，这段代码把 `next_token_id` 移回 CPU 后再拼接，是为了保持示例简单。真实实现里会尽量减少 CPU/GPU 来回拷贝。

### 7.8 更合理的设备处理

上面的示例为了易懂，设备处理略粗糙。更合理的写法是让 token 始终在模型设备上，最后再 decode。

### 7.9 停止条件

例如 batch 中有 8 个请求，其中 3 个已经 EOS，另外 5 个还在生成。框架要把已结束请求移出 running set，并释放它们的 KV Cache，而不是等所有请求一起结束。

### 7.10 为什么这个版本很慢

这就是下一步要引入 KV Cache 的原因。KV Cache 会让 decode 阶段只处理新 token，并复用历史 key/value。

### 7.11 和 transformers.generate 的关系

只有拆开之后，才能继续理解 scheduler 和 continuous batching。

### 7.12 最小代码骨架

本节把 tokenizer、model wrapper、sampling 和 generate loop 组合为一条教学级生成路径，说明组件如何衔接以及该骨架尚未承担 KV cache、batch 和 streaming 的范围。

### 7.13 这个骨架如何升级

这个骨架随后会分别引入采样、KV Cache、batched prefill 和 batched decode；每次升级都保持 Request、ModelWrapper 和输出协议的边界不变。

### 7.14 常见误区

`generate()` 是封装接口。理解 serving engine 需要知道 forward、logits、token selection、cache 和 stopping 是如何配合的。

### 7.15 面试追问

本节集中追问“最小 generate loop 包含哪些步骤”、“logits 的形状是什么，为什么只取最后一个位置”、“greedy decoding 是什么，有什么优缺点”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 7.16 小练习

本节围绕“实现最小 tokenizer、model wrapper 和 generate loop”安排核心模块实现、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 7.17 本章小结

我们把生成过程拆成了文本编码、模型 forward、logits 选择、token 追加、停止判断和文本解码。这个版本故意不使用 KV Cache、不支持 batch、不支持 streaming，因此性能很差，但结构清晰。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
