# 第 8 章 实现 greedy、top-k、top-p 和 temperature sampling

## 中心思想与范围

本章把下一个 token 的选择独立为 sampling 模块，讲清 logits 到概率的变换、greedy/top-k/top-p/temperature 的作用与组合关系，以及随机性、停止条件和实现边界。

## 结构与知识范围

### 8.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把下一个 token 的选择独立为 sampling 模块，讲清 logits 到概率的变换、greedy/top-k/top-p/temperature 的作用与组合关系，以及随机性、停止条件和实现边界。

### 8.1 为什么要单独实现 sampling

在 generate loop 中，模型 forward 只负责给出 logits。真正决定下一个 token 的，是 sampling 模块。

### 8.2 logits、概率和采样

模型输出 logits，logits 不是概率，而是未归一化分数。

### 8.3 Greedy Decoding

Greedy 适合知识问答、分类式输出、格式稳定任务，也适合排查 serving engine 的确定性问题。

### 8.4 Temperature

实现时要注意 `temperature=0` 不能直接做除法，通常单独走 greedy。

### 8.5 Top-k Sampling

例如词表有 50000 个 token，但 `top_k=50`，那么每一步只从分数最高的 50 个 token 中采样。

### 8.6 Top-p Sampling

Top-p 也叫 nucleus sampling。它不是保留固定数量 token，而是保留累计概率达到 p 的最小 token 集合。

### 8.7 组合顺序

不同框架在细节上可能略有差异，但核心思想一致：先修改候选分布，再采样。

### 8.8 Sampler 类

这样结构更清楚，后续加入 repetition penalty、stop token、logprobs 也更方便。

### 8.9 随机种子和可复现性

所以面试里不要轻易承诺“设置 seed 就一定完全可复现”。更稳妥的说法是：单机单请求简单路径可以尽量复现，复杂 serving 场景需要额外控制执行顺序和底层确定性。

### 8.10 参数如何影响输出

这只是经验，不是硬规则。不同模型、任务和业务对参数的敏感度不同。

### 8.11 Sampling 和 Serving Engine

在 serving engine 中，sampling 不是全局固定的。不同请求可能有不同参数。

### 8.12 常见误区

sampling 会影响输出长度、是否重复、是否命中 stop，从而影响 decode 轮数、TPOT 和成本。

### 8.13 面试追问

本节集中追问“logits 和概率有什么区别”、“greedy decoding 怎么实现”、“temperature 如何影响概率分布”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 8.14 小练习

本节围绕“实现 greedy、top-k、top-p 和 temperature sampling”安排机制推理、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 8.15 本章小结

Greedy 适合确定性和 debug；temperature 控制分布随机性；top-k 固定保留高分 token；top-p 根据累计概率动态保留候选集合。把采样逻辑封装成 sampler 后，generate loop 的结构更接近真实 serving engine。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
