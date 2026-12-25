# 第 35 章面向初学者与工程面试的正文精修记录

- 日期：2026-12-09
- 正文：book-24-llm-inference-engine/chapters/35-prefill和decode的资源画像为什么不同.md
- 任务：用户设定本轮核心 goal 为初学者读得懂、表达直白偏实战，并能与企业资深项目工程师面试官讨论；按写作规范 02 的锚点和可组合支架展开。用户要求继续第六册之后的内容，不能因单章完成就停止。
- 修改模式：主题思想不变重写；保留 02a 的 35.0–35.25 全部标题与顺序，重建段落和解释主线。

## 诊断

旧稿把“Prefill compute-bound、Decode memory-bound”以及 TTFT/TPOT 对应关系写得近乎固定结论；Decode 的内存压力几乎只讲 KV，漏掉低并发下模型权重访问和 batch 对画像的影响。把 decode-first 的后果直接写成 prefill 饥饿，未充分限定调度器、预算与公平性机制。将 chunked prefill 与 PD separation 的代价描述过粗，且缺少明确的用户侧测点、客户端/server 指标边界及可复现实测计划。原有 workload 行业标签也容易被读成固定规律。

## 重写决定

- 以“已有请求 B 正在流式输出，长 prompt 请求 A 到达”为贯穿场景，串起资源画像、两类调度取舍、TTFT/TPOT、chunked prefill 与 PD 分离。
- 先用生命周期与具体请求解释阶段，再用对齐表归纳资源倾向；不以公式开篇。
- 补上模型权重和 KV 都可能产生 Decode 内存流量；说明 batch、上下文、模型、硬件和 kernel 改变瓶颈，compute-bound/memory-bound 仅作有条件判断。
- 区分 Prefill/Decode 的机制职责和 scheduler 资源调度；将 prefill-first/decode-first 的代价写成依赖条件的风险，不说成必然。
- 解释客户端 TTFT、ITL 和 request-level TPOT 的具体口径，并提示 speculative/multi-token stream、前端网络和服务端测点的差异。
- 用流程图和决策步骤对照 chunked prefill 与 PD 分离；加上 KV transfer、模型副本、带宽、路由、排队、故障恢复、资源空闲与总成本。
- 加入按长度/并发分桶的观测指标和对照实验设计。章节只给读者练习，本轮没有运行 benchmark 或服务。
- 新研究证据记入 research/book-24-llm-inference-engine/book24-prefill-decode-resource-profile-evidence-2026-12-09.md；不复用论文性能数字作为正文保证。下一章按既定路线为第 36 章“PD 分离解决什么问题”。

## 证据与验收

- 使用 Splitwise、SARATHI、DistServe 原始论文；vLLM stable optimization、0.23 disaggregated prefilling、latest metrics/benchmark 文档；TNG 一线团队公开工程测量。来源、支持范围和版本边界见 research 记录。
- 无本地运行、benchmark 或 PDF 构建。source-backed claims 与 local-demo 明确分开。
- 交付前检查原章节标题与 outline anchors、围栏、数学标记、链接、尾部空白与 git diff --check。
- 本章完成仅表示第35章正文已精修；第36章及后续仍属于当前目标范围。
