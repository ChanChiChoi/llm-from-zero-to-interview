# 第 42 章面向初学者的实战精修记录

日期：2026-12-09

## 修改范围

- 直接重写 `book-24-llm-inference-engine/chapters/42-pd分离的优缺点适用场景和反模式.md`。
- 保留章节设计中的 42.0 至 42.34 共 35 个锚点，按请求路径、收益与成本、适用场景、反模式、替代方案、落地和面试回答逐步解释。
- 用分阶段表述解释 TTFT、TPOT/inter-token latency、PD 资源池、KV 传输和 Decode 准入；避免以公式作为开篇。
- 增加同条件对照实验、资源成本、反压、失败清理、租户治理、灰度和停止条件等实操内容。
- 增加研究证据记录：`research/book-24-llm-inference-engine/book24-pd-disaggregation-tradeoffs-evidence-2026-12-09.md`。

## 研究与结论边界

- 查阅 DistServe OSDI 2024、vLLM 当前 disaggregated prefilling 文档、SGLang 当前 PD 文档和 Mooncake FAST 2025 论文。
- 强调收益依赖流量、SLO、资源放置和网络；区分尾延迟、SLO goodput 与原始吞吐，不把论文或框架实现的结果泛化。
- 用户要求忽略旧 progress 记录；本轮未使用旧 progress 记录决定章节范围或是否修改。

## 静态检查

- 大纲与正文的 35 个锚点文字完全一致。
- 3 组代码围栏成对，章节内本地研究链接有效。
- 正文无行尾空格；`git diff --check -- book-24-llm-inference-engine/chapters/42-pd分离的优缺点适用场景和反模式.md` 通过。

## 后续

持续按当前写作规范精修后续章节，直接修改正文文件，不因旧 progress 记录跳过章节；保持面向零基础读者、实战讲解和资深工程师面试能力这一核心目标。
