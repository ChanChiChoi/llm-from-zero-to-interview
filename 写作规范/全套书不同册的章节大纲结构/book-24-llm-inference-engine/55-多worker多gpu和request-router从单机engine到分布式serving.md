# 第 55 章：多 worker、多 GPU 和 request router：从单机 engine 到分布式 serving 章节大纲

## 本章中心思想

当单 worker 开始排队，最直观的想法是再加几张 GPU。但“加 GPU”有两种完全不同的结果：可以多放几份完整模型，让不同请求并行处理；也可以把一份大模型切到多张卡上，让同一个请求由多卡协作。

## 小节中心思想与知识范围

## 55.0 本讲范围与资料

中心思想：本章聚焦把单 worker serving 扩展为多个可路由目标。这里的 worker 是 router 能够选择的 serving 实例或实例组，不一定是一张 GPU，也不一定是一个进程。

## 55.1 本章目标

中心思想：读完后，你应该能：

## 55.2 为什么需要多个 worker

中心思想：一个 worker 忙不过来时，先要确定瓶颈是什么：

## 55.3 最小多 worker 架构

中心思想：教学版请求路径可以这样画：

## 55.4 WorkerHandle

中心思想：Router 需要一份可更新的 worker 信息，但不需要知道 engine 的全部内部对象。可以把它看成一个带时间戳的能力和负载快照：

## 55.5 为什么 round-robin 不够

中心思想：Round-robin 每次把请求交给列表中的下一个 worker。它适合做简单 baseline，也能在请求成本、worker 能力和负载都接近时分散请求。

## 55.6 load-aware routing

中心思想：一个清楚、易排障的路由过程可以拆成四步：

## 55.7 请求成本估算

中心思想：请求成本至少有四个不同部分：

## 55.8 least-loaded 也不总是最优

中心思想：假设请求共享一个很长的 system prompt：

## 55.9 sticky routing

中心思想：Sticky routing 是让一类相关请求尽量回到同一个 worker。常见 key 包括 session ID、对话 ID、经过模板和 tokenizer 后的 prefix key，或模型 adapter。

## 55.10 sticky + load-aware

中心思想：一个实际策略通常是“优先找 cache owner，但不强行把所有请求留在 owner”：

## 55.11 多模型和多 adapter 路由

中心思想：Router 先确认 worker 能不能服务，再比较它忙不忙。能力过滤可能包括：

## 55.12 Replica parallel 和 tensor parallel

中心思想：多 GPU 部署中，“多个副本处理不同请求”和“一个请求跨卡协作”是两种不同扩展方式。Router 应选择 serving 实例或组；实例内部怎样用 GPU，由模型执行运行时安排。

### 55.12.1 Replica parallel

中心思想：这里的 replica parallel 指教学上的请求级独立模型副本：每个 worker group 都能处理完整请求，各自维护 engine 和 KV 状态，router 把不同请求发往不同副本。

### 55.12.2 Tensor parallel

中心思想：Tensor parallel 把模型计算切到多张 GPU，一个请求需要一组 GPU 合作完成。Router 通常把这个 GPU group 当作一个 serving endpoint，不能把组里的每张卡当作可独立接收完整请求的 worker。

## 55.13 Pipeline parallel 和 expert parallel

中心思想：Pipeline parallel 按层把模型分配到不同 GPU；expert parallel 则会把 MoE expert 放在不同 GPU，并在运行时路由 token 到对应 expert。

### 55.13.1 Pipeline parallel

中心思想：Pipeline parallel 把连续的模型层放在不同设备上。一个请求进入该 worker 后，计算会经过这些设备。对 router 来说，它依然是一个 worker group。

### 55.13.2 Expert parallel

中心思想：Expert parallel 用于把 MoE 模型中的专家分布到多个 GPU。模型内部根据 token 选择 expert，可能需要跨卡交换 token。

## 55.14 worker health check

中心思想：Heartbeat 超时能发现“worker 没有按时响应”，但不能单独证明它能接请求。还要检查：

## 55.15 请求重试

中心思想：Worker 故障后能不能重试，关键看客户端是否已经收到输出，以及原 worker 的请求是否已经停止。先区分本地未派发、已派发未响应、已开始 streaming 三个阶段。

### 55.15.1 还没开始输出

中心思想：如果请求尚未发给 worker，可以直接重新选择候选。如果已派发但尚无响应内容，只有在旧 attempt 已确认失败、取消或不可再产生有效输出时，才考虑转发到其他 worker。

### 55.15.2 已经输出 token

中心思想：客户端已经收到部分文本时，通常不能无缝重试并把新 worker 的输出接在后面。新采样可能不同，旧 worker 的 KV 和采样状态也不一定能转移。

### 55.15.3 deterministic decode

中心思想：温度为零并不自动保证跨 worker 可逐 token 重放。模型权重、tokenizer、软件版本、kernel、batch 顺序、随机状态和运行时细节都可能影响结果。

## 55.16 worker crash 后如何清理

中心思想：Router 至少要跟踪 request ID 到当前 worker/attempt 的映射，以及是否已有内容发给客户端：

## 55.17 分布式状态边界

中心思想：多 worker 系统不要把“request state”当成一个所有组件都能随便改的对象。按状态域划分 owner，再通过消息交接。

### 55.17.1 API server owns connection state

中心思想：API server 管理客户端连接、鉴权配额、stream 写入和 disconnect。客户端断开时，它通知 router 或当前 worker 发起取消；它不直接释放 KV。

### 55.17.2 Router owns routing state

中心思想：Router 管理可用 worker 列表、健康与负载快照、请求到 worker/attempt 的映射、准入判断和重试策略。它可以根据 worker 回报更新路由视图，但不拥有 worker 的活动 KV table。

### 55.17.3 Worker owns engine state

中心思想：Worker 管理自己的 scheduler、请求进度、KV blocks、prefix cache 和模型执行状态。Router 发来的 admission、cancel 或 query 要由 worker 的接口处理。

## 55.18 输出路径怎么走

中心思想：请求路由和 token 输出可以走不同网络路径。选择取决于 router 的职责、带宽、鉴权和故障处理方式。

### 55.18.1 worker 直接回 API server

中心思想：API server 选择 worker 后，后续 token stream 由 worker 直接回到 API server，或通过为该请求建立的直连通道返回。

### 55.18.2 worker 输出经过 router

中心思想：Worker 把 token event 回传给 router，再由 router 写给 API server。这种路径便于集中维护路由和请求 attempt，但 router 会承担大量流式带宽、缓冲和慢客户端背压。

## 55.19 全局 admission control

中心思想：全局 admission 不是简单把所有 worker 的 free KV blocks 相加。每个 worker 的 blocks 通常是本地资源；某个请求若不适合或无法路由到某些 worker，那些 worker 的空闲块并不能帮它完成请求。

## 55.20 多 worker benchmark

中心思想：总吞吐不能说明请求是否平均或公平地落在各 worker。报告要能从 router 选择结果追到 worker 的执行状态。

## 55.21 常见错误

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 55.22 面试高频问题

中心思想：**问：多 GPU serving 里，router 的职责是什么？**

## 55.23 标准回答模板

中心思想：如果面试官问“你会怎么设计多 GPU LLM serving 的 request router”，可以这样回答：

## 55.24 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 55.25 本章总结

中心思想：多 worker serving 不只是增加 GPU，还多了 worker 选择、健康视图、准入和请求 attempt 管理。

## 55.26 研究证据记录

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
