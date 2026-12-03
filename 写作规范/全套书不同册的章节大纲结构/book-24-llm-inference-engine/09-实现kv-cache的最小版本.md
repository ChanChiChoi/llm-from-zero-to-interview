# 第 9 章 实现 KV Cache 的最小版本

## 中心思想与范围

本章从重复计算出发实现最小 KV cache 路径，解释 prefill 如何建立历史 K/V、decode 如何只处理新 token 并追加缓存，以及 Cache 对象、mask、position 与模型接口如何协同。

## 结构与知识范围

### 9.0 本讲范围与资料

本节界定本章的学习范围与责任边界：从重复计算出发实现最小 KV cache 路径，解释 prefill 如何建立历史 K/V、decode 如何只处理新 token 并追加缓存，以及 Cache 对象、mask、position 与模型接口如何协同。

### 9.1 naive loop 的重复计算

历史 token 会被一遍遍重新计算。自回归生成真正需要的是：历史已经算过的 key/value 保存起来，每轮只处理新 token。

### 9.2 KV Cache 保存了什么

生成新 token 时，新 token 的 query 需要和历史 token 的 key/value 做 attention。历史 token 的 key/value 在 causal decoder 中不会因为后面生成新 token 而改变，所以可以缓存。

### 9.3 Prefill 和 Decode 中的 cache

也就是说，prefill 建立初始 cache，decode 不断扩展 cache。

### 9.4 Hugging Face 中的 past_key_values

很多 causal LM 支持 `use_cache=True`，并在输出中返回 `past_key_values` 或新版 cache 对象。

### 9.5 修改 ModelWrapper

我们先把 `ModelWrapper.forward` 改成支持 cache。

### 9.6 带 KV Cache 的 generate loop

这段代码已经体现了 prefill 和 decode 的区别：第一次 forward 输入完整 prompt，后续 forward 只输入新 token。

### 9.7 更清晰的 prefill/decode 写法

为了贴近 serving engine，可以把 prefill 和 decode 拆成两个函数。

### 9.8 cache 的显存公式

前面的 `2` 来自 key 和 value 两份缓存。

### 9.9 为什么 cache 会影响并发

所以 serving engine 不只是“用不用 cache”，还要管理 cache：分配、释放、复用、抢占、分页、迁移。

### 9.10 attention_mask 和 position_ids

真实模型调用里，除了 `input_ids` 和 `past_key_values`，常常还要处理 `attention_mask` 和 `position_ids`。

### 9.11 cache 和输出一致性

理论上，在相同采样策略、相同随机种子、相同模型实现下，使用 KV Cache 和不使用 KV Cache 应该得到等价结果。

### 9.12 这个版本还缺什么

最小 KV Cache 版本仍然不是 serving engine。

### 9.13 常见误区

使用 cache 时，decode 通常只传最新 token，同时传入 `past_key_values`。完整历史已经体现在 cache 中。

### 9.14 面试追问

本节集中追问“KV Cache 保存的是什么”、“为什么 KV Cache 能加速自回归 decode”、“Prefill 和 Decode 在 cache 使用上有什么区别”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 9.15 小练习

本节围绕“实现 KV Cache 的最小版本”安排机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 9.16 本章小结

naive generate loop 每轮重复计算完整历史序列，KV Cache 通过保存历史 key/value，让 decode 阶段只计算新 token。最小实现依赖 `past_key_values`：prefill 输入完整 prompt 并建立 cache，decode 输入最新 token 并更新 cache。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
