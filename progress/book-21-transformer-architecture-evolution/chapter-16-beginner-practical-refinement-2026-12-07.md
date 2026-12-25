# 第 16 章面向小白与工程面试的精修记录

## 本轮目标

依照写作规范 02 的教学锚点，保留“decoder-only 如何支持通用 LLM”这一章中心，用一个客服工单例子串起分类、抽取、摘要和生成；把架构、训练目标和任务格式拆开说明，并把论文比较落到工程选型边界。

## 完成内容

- 以客服工单作为开篇和贯穿示例，解释模型收到什么、生成什么。
- 用同一翻译任务对比 Encoder-only、Encoder-decoder 和 Decoder-only 的信息流。
- 通过填空练习说明 next-token 的训练与逐步推理，避免公式先行。
- 解释统一续写接口如何覆盖多种任务，并指出分类质量、结构化格式和工具权限仍须单独验收。
- 用 GPT-3、T5、BigScience 和 2025 RedLLM 预印本说明实验结论依赖目标、微调、任务和训练预算。
- 增加企业选型矩阵和可用于资深工程面试的理由、边界与验证办法。

## 文件

- 正文：`book-21-transformer-architecture-evolution/chapters/16-Decoder-only与通用LLM.md`
- 研究证据：`research/book-21-transformer-architecture-evolution/decoder-only-general-llm-practical-evidence-2026-12-07.md`
- 本记录：`progress/book-21-transformer-architecture-evolution/chapter-16-beginner-practical-refinement-2026-12-07.md`

## 验收状态

- 正文章节组织和主体：已完成，保持 16.1–16.6。
- 静态检查通过：16.1–16.6 共 6 节；8 个 Markdown 链接，其中 3 个本地链接全部存在；6 条代码围栏闭合；正文与研究/进度记录无尾随空格；`git diff --check` 通过。
- 自动化测试与 PDF 构建：未执行。

## 后续

继续审阅第 17 章及后续章节，不依照旧 progress 记录决定跳过。
