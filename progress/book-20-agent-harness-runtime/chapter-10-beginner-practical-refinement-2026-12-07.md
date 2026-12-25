# 第二十册第十章精修记录

日期：2026-12-07
章节：[10-evaluation-harness.md](../../book-20-agent-harness-runtime/chapters/10-evaluation-harness.md)

## 本轮目标

遵循本次全书精修的核心目标：以小白读者为起点，使用平铺直叙、可跟着做的解释，帮助读者形成企业项目工程师面试所需的实战判断；优先组合写作规范 02 中的教学锚点，不把公式和术语放在操作过程之前。

## 锚点与范围

- 保留原章目录和 Evaluation Harness 的章节契约：固定任务与环境，使用验收器判断结果，记录可比较条件。
- 延续贯穿全章的合成“资料页首选名称/账户名回退”任务，将固定任务包、基线/候选配置、独立运行、验收证据和报告结果串成一条路径。
- 保留 mock/真实集成、安全副作用、错误归类、分母、成本和重复运行等原有实战内容；未重写已清楚且准确的机制段落。

## 正文调整

- 在对象表前用白话解释基线配置（baseline）与候选配置（candidate）；把任务夹具写成可以重开的固定任务包，并解释一次 attempt/run 和实验的区别。
- 解释 Trace 与 Artifact 在本章流程图中的用途；首次出现 mock、hard condition、flaky、Metric Registry 等词时补上中文含义。
- A—E 对照先解释哪四项任务可比、哪一项因环境未就绪不能启动，再用计数说明 50%、75% 和 25 个百分点；移除变量公式和 TeX 数式。
- 将配对比较、随机种子、`.env`、墙钟时间、分子/分母和 rubric 的首次解释改得更直白。
- 将 OpenAI Agents SDK 与 Inspect 资料核对日期更新为 2026-12-07；ANCHOR 引用从 v2 更新到核验日最新 v3。SWE-Gate 数字核对通过，保留为特定论文实验结果并补清适用边界。

## 证据记录

- 现行 OpenAI Agents SDK Testing 文档确认内存态确定性工具适用于 SDK/应用编排边界，外部 provider 与协议行为需通过真实适配器或集成环境测试。
- Inspect 官方 scoring policy 区分有效 verdict、评分错误和 unscored 样本；这些状态对分母的处理是 Inspect 实现规则，不作为全行业统一规则。
- SWE-Gate arXiv v1 数字和 ANCHOR arXiv v3 diff/trajectory 评估设计已核实；详见[研究证据记录](../../research/book-20-agent-harness-runtime/book20-ch10-evaluation-harness-current-evidence-2026-12-07.md)。

## 状态

- 正文本轮已精修，章节标题和小节顺序保留。
- 静态检查完成：正文 266 行、1 个 Mermaid 块，代码围栏成对；7 个 Markdown 链接中 3 个为本地链接且均存在；未发现公式标记或尾随空格；`git diff --check` 通过。
- 未运行测试或 PDF 构建；这些不属于本轮要求的验证范围。
- 全书持续目标未完成。下一步继续第二十册第十一章，然后按用户要求向后推进，不因本章完成而停止。
