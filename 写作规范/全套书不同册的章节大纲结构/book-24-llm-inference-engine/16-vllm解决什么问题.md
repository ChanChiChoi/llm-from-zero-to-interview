# 第 16 章：vLLM 解决什么问题 章节大纲

## 本章中心思想

第二部分我们从 0 搭了 MiniEngine。现在让它接收三个请求：A 已经开始 decode，B 刚做完 prefill，C 在 waiting queue 里等着。

## 小节中心思想与知识范围

## 16.0 本讲范围与资料

中心思想：本章聚焦四件事：

## 16.1 为什么要从 MiniEngine 过渡到 vLLM

中心思想：MiniEngine 已经会把请求放进 waiting queue、选择请求做 prefill、让 DecodeGroup 继续生成，并在结束后清理请求。它适合教学，因为你能逐行追踪状态。

## 16.2 vLLM 的核心定位

中心思想：从工程分层看，vLLM 是模型推理与 serving engine。当前文档展示了 Python 离线入口、在线 API server、Engine Core、scheduler、KV cache 管理和 GPU worker 等组件；在线部署也可以提供 HTTP API。

## 16.3 vLLM 之前的痛点

中心思想：沿一次请求的生命周期看问题，比先背几个术语容易。

## 16.4 PagedAttention 解决什么

中心思想：先看操作系统分页的直觉：程序使用逻辑地址，不要求对应内容在物理内存里一整段连续。PagedAttention 借用这种“逻辑位置和物理位置分开映射”的思路管理 KV Cache。

## 16.5 Continuous Batching 解决什么

中心思想：静态批处理常见的问题是：一批请求被当作一个整体执行，快请求结束后仍受慢请求牵制，新请求要等这一批结束才能开始。Orca 论文提出在模型每次迭代之间重新调度：engine 返回本轮输出后，scheduler 可以移除完成请求，再选择下一轮请求。

## 16.6 vLLM 和 MiniEngine 的对比

中心思想：以下比较的是本书的教学版 MiniEngine 与 vLLM 当前 V1 文档所描述的系统方向。MiniEngine 是为了讲清机制而简化的，不是与 vLLM 同规格的竞品。

## 16.7 vLLM 不只是 PagedAttention

中心思想：PagedAttention 很重要，但一个请求能完成还需要许多组件一起工作。当前 vLLM V1 架构文档把在线路径大致分成：

## 16.8 vLLM 的请求视角

中心思想：把一次共享前缀请求从头跟到尾：

## 16.9 为什么 KV Cache 是 vLLM 的核心

中心思想：模型权重通常是在服务启动时加载的一块固定成本。KV Cache 则随活动请求和已处理上下文变化：请求越多、上下文越长、输出越长，需要保留的状态通常越多。

## 16.10 为什么调度是 vLLM 的核心

中心思想：有空闲 KV blocks 不代表请求就会自动高效运行。scheduler 还要决定每一步把计算预算给谁：继续推进正在生成的请求，还是处理等待请求的 prompt，是否分块处理长 prompt，cache 不够时要不要抢占某个运行请求。

## 16.11 vLLM 适合什么场景

中心思想：当你有多条在线生成请求、输入输出长度不一，需要服务端维护 KV Cache 并希望 scheduler 动态管理请求时，vLLM 是一个值得评估的候选。它还提供 API server、模型执行和多种调度/缓存功能，适合用来学习现代 serving engine 的组成。

## 16.12 vLLM 与其他 runtime 的关系

中心思想：实际项目可能评估 vLLM、SGLang、TensorRT-LLM、TGI、Triton backend 或 llama.cpp 等系统。它们的目标硬件、模型覆盖、API、调度、KV 管理和部署方式不完全相同；不能只看一个榜单或一张吞吐表就下结论。

## 16.13 如何阅读 vLLM 源码

中心思想：读源码先固定版本。文档里的类名、文件路径、配置项和 process topology 会变化；当前 `latest` 文档只能说明检索时版本的架构，不能自动代表你线上部署的 tag。

## 16.14 常见误区

中心思想：**误区一：vLLM 只是把单次 `generate()` 跑得更快。** 它提供的是 serving engine 和相关入口，核心还包括多请求调度、KV Cache 和生命周期管理。

## 16.15 面试追问

中心思想：**问：vLLM 主要解决什么问题？**

## 16.16 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 16.17 本章小结

中心思想：MiniEngine 帮我们看清基础请求流程，也让固定 DecodeGroup、简化 cache 管理和请求生命周期边界显现出来。vLLM 把 KV Cache 和调度作为 serving engine 的核心资源来管理。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
