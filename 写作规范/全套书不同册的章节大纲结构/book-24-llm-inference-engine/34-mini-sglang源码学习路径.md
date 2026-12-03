# 第 34 章 mini-sglang 源码学习路径

## 中心思想与范围

本章提供 mini-SGLang 源码学习路线，从运行请求和定位入口开始，追踪 runtime 状态、scheduler、KV/radix cache 与执行路径，帮助读者围绕机制提问和记录版本边界，而不是按类名漫游。

## 结构与知识范围

### 34.0 本讲范围与资料

本节界定本章的学习范围与责任边界：提供 mini-SGLang 源码学习路线，从运行请求和定位入口开始，追踪 runtime 状态、scheduler、KV/radix cache 与执行路径，帮助读者围绕机制提问和记录版本边界，而不是按类名漫游。

### 34.1 本章目标

本节列出本章的可检验目标，涵盖：为什么要先读 mini-sglang，而不是直接啃完整 SGLang；阅读 mini-sglang 前应该具备哪些概念地图；如何按请求生命周期读源码；如何把代码模块映射到 SGLang Runtime 总览；如何重点观察 RadixAttention、scheduler、structured output。

### 34.2 为什么需要教学项目

mini-sglang 的学习目标不是“记住所有类名”，而是建立一套源码阅读坐标系。

### 34.3 阅读前的概念地图

读 mini-sglang 前，建议先把前面几章的概念串起来。

### 34.4 不建议的阅读方式

本节围绕“不建议的阅读方式”梳理文件名很多，不知道主线、配置细节太多，忘了请求生命周期、看到 scheduler 不知道它的输入输出等关键内容，说明其在请求执行或资源管理中的作用。

### 34.5 推荐阅读顺序

第六步：RadixAttention / prefix sharing。

### 34.6 第一步：跑通最小请求

如果你拿到 mini-sglang 源码，第一步不是读代码，而是跑通最小请求。

### 34.7 第二步：找到入口层

本节通过对照表梳理“第二步：找到入口层”，围绕外部字段、内部字段、作用等维度分析机制差异和适用条件。

### 34.8 第三步：请求对象和状态机

如果只看模型 forward，不看 request state，就读不懂 serving engine。

### 34.9 第四步：scheduler 主循环

Scheduler 是最重要的模块之一 需要关注：waiting queue；running requests；token budget；sequence budget。

### 34.10 第五步：KV cache 和 memory pool

如果 mini-sglang 为了教学简化了 paged layout，也没关系。

### 34.11 第六步：RadixAttention

RadixAttention 是 mini-sglang 最值得重点看的部分之一。

### 34.12 第七步：model runner

Model runner 把 scheduler 的计划转成模型 forward。

### 34.13 第八步：sampler

如果 mini-sglang 没有完整 structured output，也可以记录它缺失在哪里，以及完整 SGLang 会如何补上。

### 34.14 Structured output 源码怎么读

如果源码里用的是简化 grammar，也要抓住这个接口边界。

### 34.15 Tool use 源码怎么读

这是合理的，因为真实工具执行应该在应用层处理权限、超时和安全。

### 34.16 Streaming 源码怎么读

Streaming 和 scheduler 是相互影响的。

### 34.17 推荐做的 8 个实验

观察 scheduler 如何安排 prefill/decode。

### 34.18 源码笔记模板

建议每个模块用同一个模板记笔记。

### 34.19 如何从 mini-sglang 过渡到真实 SGLang

读完 mini-sglang 后，再读真实 SGLang。

### 34.20 和本书前面章节的对应关系

本节通过对照表梳理“和本书前面章节的对应关系”，围绕源码模块、对应章节、重点问题等维度分析机制差异和适用条件。

### 34.21 面试中怎么讲 mini-sglang

面试官不一定关心你背了多少文件名 需要关注：我先跑通最小请求；然后沿请求生命周期看入口、request state、scheduler、KV cache、model runner、sampler、output；我重点看了 RadixAttention 如何做 longest prefix match、insert、split 和 eviction；我用几个共享前缀请求验证了 radix tree 如何变化。

### 34.22 常见误区

Serving engine 的难点在 scheduler、KV cache、streaming 和状态管理，不只是 forward。

### 34.23 面试官会怎么问

回答要点：先跑通最小请求，再沿 request lifecycle 阅读入口、request state、scheduler、KV cache、RadixAttention、model runner、sampler、output，不从文件顺序乱读。

### 34.24 标准回答模板

本节梳理“你如何学习 mini-sglang 源码”的回答范围，聚焦提供 mini-SGLang 源码学习路线，从运行请求和定位入口开始，追踪 runtime 状态、scheduler、KV/radix cache 与执行路径，帮助读者围绕机制提问和记录版本边界，而不是按类名漫游。

### 34.25 小练习

本节围绕“mini-sglang 源码学习路径”安排架构或状态图、教学实现等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 34.26 本章总结

读源码时要始终沿请求生命周期走：入口、request state、scheduler、KV cache、RadixAttention、model runner、sampler、structured output、streaming 和 cleanup。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
