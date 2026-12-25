# 第 31 章：Speculative Decoding 在 SGLang 中的角色 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 31.0 本讲范围与资料

中心思想：本章回答一个服务端问题：用户正在等模型继续输出时，能不能少做几轮昂贵的大模型 decode，同时仍按约定生成结果？Speculative decoding（推测解码）给出的办法是：先由一个较快的候选来源提出后续 token，再让目标模型检查；通过检查的部分一起提交，没通过的部分按目标模型的规则处理。

## 31.1 本章目标

中心思想：读完本章，应能做四件事：

## 31.2 为什么 decode 阶段慢

中心思想：假设用户要求模型把三条订单记录整理成一句摘要。Prompt 已经处理完，模型开始往外写。第一段可能是“订单 381”，接下来模型才知道它已经写了什么，并据此决定后续 token。

## 31.3 核心思想：先猜，再验

中心思想：一轮的主线可以先记成：

## 31.4 Draft 和 target

中心思想：Draft 并不是另一个“负责质量、target 只做兜底”的模型。即使候选完全不可靠，target 也必须按它的验证规则继续生成；这种情况下性能通常不划算，但不能因此把未验证的候选直接当成 target 输出。

## 31.5 Verify 和 accept length

中心思想：用同一条订单摘要走一轮。已确认的前文是“订单 381：退款”。Draft 提出三个候选：

## 31.6 为什么它不改变输出分布

中心思想：“推测解码保持目标模型的输出”需要说清楚条件。

## 31.7 最小伪代码

中心思想：下面是展示请求状态如何前进的教学伪代码，不是 SGLang 的 API 或可运行程序。不同算法的候选格式和采样细节有差异，实际服务按对应实现处理。

## 31.8 主要优化什么指标

中心思想：推测解码主要减少 target 为生成输出而逐轮执行的次数，因此优先观察 decode 相关指标：

## 31.9 收益取决于什么

中心思想：上线判断可以用一笔账来理解：每轮省下多少 target decode 工作，是否超过 draft、验证、状态管理和资源挤占带来的成本。

## 31.10 接受率为什么会变化

中心思想：同一个 draft 在两个流量池里也可能表现不同。比如，客服订单摘要主要复用固定格式，开放式产品建议则表达变化更大；但仅凭任务名不能断言谁的接受率一定更高。需要对真实 prompt、采样参数、输出阶段和并发分别测量。

## 31.11 SGLang 支持的 speculative decoding 类型

中心思想：SGLang 不是只有一个固定的“推测解码开关”。在 v1.0.0 官方指南中能看到 EAGLE/EAGLE3、MTP、UNO、DFLASH、STANDALONE、NGRAM 等路径；文档的算法选项表、硬件平台指南与 release 说明并非处处列出相同名称或能力。

## 31.12 EAGLE / EAGLE3 的定位

中心思想：要分清几个版本的做法：原始 EAGLE 在 target 的特征层上自回归地产生 draft；EAGLE2 在此基础上使用随当前上下文变化的 draft tree；EAGLE3 则转向直接预测 token，并融合 target 的多层特征。

## 31.13 Standalone draft model

中心思想：Standalone 路线最容易画出组件图：线上有 target 和一个更小的 draft 模型。Draft 根据已确认前缀连续提出候选，target 进行验证。

## 31.14 NGRAM speculative decoding

中心思想：NGRAM 不加载独立 draft LLM，而是从已出现的 token 片段中寻找可复用的后续文本。例如，输出已经出现过固定的 JSON 字段序列或重复的模板片段，系统可尝试把相同前缀后面曾出现的 token 作为候选，再交给 target 验证。

## 31.15 MTP：Multi-Token Prediction

中心思想：Multi-Token Prediction（MTP，多 token 预测）指模型训练或结构里包含预测多个未来 token 的能力。若目标 checkpoint 和推理框架都支持，就可以用这些 head 或关联模块给推测解码提供候选；这时不一定需要额外加载一个完整小模型。

## 31.16 Adaptive speculative decoding

中心思想：固定候选步数对所有请求和并发不一定合适。步数太少时，可能很快接受完却没提出更多候选；步数太多时，后面可能多次被拒绝，浪费 draft 和 verify 资源。Adaptive speculative decoding 根据近期运行结果调整后续轮次使用的步数或候选宽度。

## 31.17 Speculative decoding 和 scheduler

中心思想：没有推测解码时，scheduler 为一批请求安排本轮 decode。启用后，每个请求可以有不同数量的候选、不同接受长度和不同临时状态。验证之后，有些请求一次前进多 token，有些只前进一两个；下一轮的有效长度和资源需求也随之改变。

## 31.18 和 KV cache 的关系

中心思想：KV cache 保存模型处理过的上下文状态，避免每一步都把全部前文重新计算。推测解码会临时处理还没有正式确认的候选，因此运行时必须区分两类状态：

## 31.19 和 RadixAttention 的关系

中心思想：RadixAttention / prefix cache 关注相同前缀的 KV 状态能否复用，常用于减少重复 prefill 工作；推测解码关注生成阶段怎样少做 target decode 轮次。

## 31.20 和 structured output 的关系

中心思想：Structured output（结构化输出）要求生成符合 JSON Schema、grammar 或工具调用协议。Target 的验证必须遵守当前请求的约束状态；若 draft 提出的 token 不符合约束，候选通常会更难通过，具体接受路径由算法和 runtime 集成决定。

## 31.21 和 streaming 的关系

中心思想：用户通过 streaming 接收输出时，服务端只应发送已经确定的 token。推测轮次可能一次接受多个 token，所以服务端内部每轮前进数量和客户端看到的事件数量不是同一个概念。

## 31.22 参数调优直觉

中心思想：先弄清参数控制的是什么，再动参数。SGLang 常见参数名称包括 `speculative-algorithm`、`speculative-draft-model-path`、`speculative-num-steps`、`speculative-eagle-topk` 和 `speculative-num-draft-tokens`；不同算法对这些参数的解释和可用范围可能不…

## 31.23 关键监控指标

中心思想：SGLang v1.0.0 源码定义了几个推测相关指标。部署时先确认实际版本确实暴露这些名称，并查看 label、采样窗口和采集方式：

## 31.24 常见性能现象

中心思想：看到这些现象先定位阶段，再改参数。不要同时升级模型、切换 draft、换 attention backend 并调 steps；一次改多个变量后很难判断哪个因素造成回归。

## 31.25 OOM 和显存问题

中心思想：推测解码可能增加显存占用，具体取决于算法和架构。额外用量可能来自独立 draft 权重、draft 的 KV、target 验证用的临时状态、分支候选、CUDA Graph 和 workspace。

## 31.26 什么时候适合开启

中心思想：适合进入试验的条件：

## 31.27 和 PD 分离的关系

中心思想：PD 分离把 prefill 和 decode 放到不同资源池，目的是分别配置和扩展两类工作。推测解码主要改 decode 阶段的执行，因此通常先从 decode worker 的候选来源、显存余量和吞吐来评估。

### 31.27.1 MTP、EAGLE、NEXTN 与 DSpark：draft 来源要分层

中心思想：这些名字回答的问题并不完全相同：

## 31.28 常见误解

中心思想：**误解一：小模型负责最终回答，target 只在出错时兜底。**

## 31.29 面试官会怎么问

中心思想：**问：推测解码为什么可能减少用户等输出的时间？**

## 31.30 标准回答模板

中心思想：如果面试官问“你怎么评价 serving 系统里的 speculative decoding”，可以这样回答：

## 31.31 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 31.32 本章总结

中心思想：推测解码的完整路径是：候选来源读取已确认前缀并提出 token，target 检查候选，运行时接受一段、处理拒绝位置，再把确定结果提交给请求、cache 和 streaming。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
