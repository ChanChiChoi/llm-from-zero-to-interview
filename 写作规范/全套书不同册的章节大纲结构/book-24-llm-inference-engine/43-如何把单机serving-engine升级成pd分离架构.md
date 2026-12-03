# 第 43 章 如何把单机 Serving Engine 升级成 PD 分离架构

## 中心思想与范围

本章以教学版单机 engine 为起点，将请求状态、prefill/decode、KV ownership、worker 接口和 router/gateway 逐步显式化，形成可核验的 PD 拆分升级路径，并标明跨机传输和真实运行时未覆盖的部分。

## 结构与知识范围

### 43.0 本讲范围与资料

本节界定本章的学习范围与责任边界：以教学版单机 engine 为起点，将请求状态、prefill/decode、KV ownership、worker 接口和 router/gateway 逐步显式化，形成可核验的 PD 拆分升级路径，并标明跨机传输和真实运行时未覆盖的部分。

### 43.1 本章目标

本节列出本章的可检验目标，涵盖：单机 serving engine 中哪些模块会阻碍 PD 分离；为什么不能直接把 prefill() 和 decode() 拆成两个服务；升级前需要先抽象哪些接口；Request state、KV metadata、scheduler state 应该如何拆分；Prefill worker 和 Decode worker 的职责如何重新定义。

### 43.2 先看单机 Engine 长什么样

本节围绕“先看单机 Engine 长什么样”梳理：请求输入和采样参数；当前生成到第几个 token；KV cache block 分配结果；prefill 是否完成。

### 43.3 为什么不能直接拆两个服务

如果这些问题没有答案，拆服务只会得到一个更慢、更脆弱的 unified engine。

### 43.4 升级前要先做的模块边界

Model runner 可以读写 KV，但 KV block 的生命周期、分配、释放、metadata 应该由 KV manager 管。

### 43.5 单机 Engine 的状态拆分

这类状态不能只存在于某个 worker 的 Python 对象里，因为 decode worker 必须能根据它接管请求。

### 43.6 第一步：把 Prefill 和 Decode 变成显式阶段

很多教学 engine 里，prefill 和 decode 虽然概念上不同，但代码上混在 `step()` 里。

### 43.7 第二步：抽象 Model Runner 接口

也就是说，decode 应该通过 `kv_metadata` 找到已经生成的 KV，而不是依赖同一个 Python 对象引用。

### 43.8 第三步：抽象 KV Cache Manager

PD 分离里最关键的不是 worker 拆分，而是 KV 生命周期。

### 43.9 第四步：把 Scheduler 拆成两类

Unified engine 里通常只有一个 scheduler 需要关注：Prefill scheduler；Decode scheduler；prompt token 数；chunk size。

### 43.10 第五步：引入 Router 状态机

Router 在 PD 分离里不是普通负载均衡。

### 43.11 第六步：把 Worker 角色显式化

原来的 engine worker 是全能型 需要关注：接收 prompt token；运行 prefill；写入本地 KV；生成首 token 或 prefill logits。

### 43.12 第七步：先做 Same-Node PD

如果 same-node PD 都无法带来收益，直接 cross-node PD 通常更危险。

### 43.13 第八步：接入 KV Transfer

第四，decode 不能在 KV 未 ready 时盲目开始。

### 43.14 第九步：重新设计 Streaming 路径

第二，Decode worker stream 给 router/API server，再由 API server 转发给 client。

### 43.15 第十步：引入 Backpressure

PD 分离后，系统不再是一个队列，而是多个队列 需要关注：prefill 太快，decode 接不住，KV 堆积；decode 太满，prefill 做了很多无效工作；transfer backlog 增长，TTFT p99 爆炸；router 继续接请求，最终所有队列一起雪崩。

### 43.16 第十一步：加完整观测

没有观测，不要上线 PD 分离 需要关注：prefill GPU utilization；decode GPU utilization；prefill input tokens/s；decode output tokens/s。

### 43.17 第十二步：灰度和回滚

注意：已经进入 decode 的 streaming 请求，不一定能无损回滚。

### 43.18 一个推荐演进路线

目标：让 engine 内部有清晰的 request state、prefill stage、decode stage、KV manager。

### 43.19 最小可行 PD 原型

一个教学级最小 PD 原型可以这样设计 需要关注：多租户；prefix-aware routing；remote KV cache；自动扩缩容。

### 43.20 关键接口设计示例

本节通过 submit、prefill 完成、KV transfer、decode 分配和流式输出接口，明确请求状态交接点以及失败恢复所需的信息。

### 43.21 容量规划怎么变

Unified engine 里，容量规划通常看整体 QPS、GPU 利用率、显存和延迟。

### 43.22 故障处理设计

很多线上问题不是请求失败本身，而是失败后 KV 没释放，最终把显存耗尽。

### 43.23 数据一致性问题

如果使用随机采样，需要考虑 RNG seed、temperature、top-p、repetition penalty 等状态是否在 decode worker 上完整恢复。

### 43.24 与 Prefix Cache 的关系

不要一开始同时做 PD 分离、prefix-aware decode routing 和 remote KV cache。

### 43.25 与 Chunked Prefill 的关系

Chunked prefill 是升级 PD 前常见的中间态。

### 43.26 常见改造反模式

表现是 prefill service 和 decode service 都依赖同一个巨大 engine 对象，最终状态同步一团乱。

### 43.27 面试官会怎么问

回答要点：先不要直接拆服务，而是先显式化 request stage，抽象 model runner 的 prefill/decode 接口，抽象 KV cache manager 和 KV metadata，再引入 router 状态机、双 scheduler、prefill/decode worker role 和 KV transfer。落地上先做同进程逻辑 PD，再 same-node PD，最后 cross-node PD，并配套观测、backpressure、灰度和回滚。

### 43.28 标准回答模板

本节梳理“你如何把单机 serving engine 改造成 PD 分离架构”的回答范围，聚焦以教学版单机 engine 为起点，将请求状态、prefill/decode、KV ownership、worker 接口和 router/gateway 逐步显式化，形成可核验的 PD 拆分升级路径，并标明跨机传输和真实运行时未覆盖的部分。

### 43.29 小练习

本节围绕“如何把单机 Serving Engine 升级成 PD 分离架构”安排架构或状态图、调度或系统设计、状态机建模、对比分析等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 43.30 本章总结

真正要做的是把单进程内的 generate 状态机拆成跨 router、prefill worker、decode worker、KV transfer backend 和 request state store 的分布式状态机。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
