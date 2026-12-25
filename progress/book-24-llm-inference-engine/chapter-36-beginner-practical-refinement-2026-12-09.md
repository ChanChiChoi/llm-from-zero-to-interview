# 第 36 章面向初学者与工程面试的正文精修记录

- 日期：2026-12-09
- 正文：book-24-llm-inference-engine/chapters/36-pd分离解决什么问题.md
- 任务：延续本轮 goal：内容面向初学者、讲解平铺直叙和偏实战，帮助读者能与资深项目工程师面试官讨论机制、诊断、收益与成本；依照 02 锚点可组合地展开；继续第六册之后内容。
- 修改模式：主题思想不变重写。保留 02a 标题顺序和中心思想，不改变章结构。

## 诊断

旧稿把 PD 分离的收益写得近乎自动成立，列出改善 TTFT、TPOT、吞吐和利用率等多项指标，但未区分阶段隔离、端到端收益和论文的 SLO goodput。把 prefill interruption、decode starvation、DP attention imbalance 当作统一引擎的通用问题，缺少特定实现边界。KV transfer、路由、跨组件状态和失败清理以名词清单为主，缺少请求生命期；异构资源、扩缩容和适用条件也没有要求读者先用运行指标证实根因。

## 重写决定

- 承接第35章同一请求场景：Decode 请求 B 正在流式输出，长 prompt 请求 A 到达。用该案例贯穿打断、饥饿、worker 分离、路由与 KV 交接。
- 先直白定义“拆阶段资源边界、不是拆模型层”，再讲分离可能改善的对象与仍需付出的成本。
- 将 SGLang 文档提及的 prefill interruption 和 DP attention imbalance 限定到该实现/文档；将 decode-first starvation 写成有条件风险。
- 把“改善哪些指标”改为两个判断：阶段隔离是否生效，以及带交接的端到端 SLO 和成本是否改善。
- 增补请求状态 owner 表、KV handoff 说明、Router 选择问题、失败路径表及测量步骤；以 TPOT/ITL、TTFT、queue、stage time 和总资源为面试讨论依据。
- 对异构资源、transfer backend 与 vLLM 实验性 feature 给出框架版本与证据边界；不复述论文性能数字作为通用承诺。
- 02a 的中心思想、36.0–36.27 标题和顺序不变。下一章承接第37章“PD 分离的系统架构”。

## 证据与验收

- 新证据记录：research/book-24-llm-inference-engine/book24-pd-separation-problem-evidence-2026-12-09.md。
- 使用 SGLang main PD 文档、DistServe/Splitwise/Mooncake 原始论文及 vLLM 0.23.0 PD 文档；没有在目标环境运行系统或传输测试。
- 完成章节标题与 outline anchor、代码围栏、公式标记、链接、尾部空白及 git diff --check 静态检查。
- 本章完成不表示第37章及后续完成，整体 goal 继续推进。
