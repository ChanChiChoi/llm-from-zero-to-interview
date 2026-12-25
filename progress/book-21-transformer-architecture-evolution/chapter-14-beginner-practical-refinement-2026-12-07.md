# 第 14 章面向小白与工程面试的精修记录

## 本轮目标

围绕写作规范 02 的知识锚点，把“归纳偏置、顺序信息、状态记忆”从术语和研究结果转成初学者能跟随的工程问题。正文仍保留第 14 章既定的 14.1–14.6 组织和中心内容，并直接更新原章节文件。

## 完成内容

- 用配置变更事件贯穿当前值、历史值和审计查询，先明确不同查询需要保留的信息。
- 对比卷积局部窗口、递归状态、Transformer 逐位置表示和外部事件库的信息路径，并解释各自需要验证的边界。
- 将位置、mask 和顺序影响放到配置事件的顺序交换测试中说明。
- 把 RNN / SSM 状态更新公式放在直觉之后，并说明公式没有保证特定历史信息会被保留。
- 把 Zoology、BASED 的实验任务和结果转成架构评测动机；限定论文的切片、合成任务和理论假设范围。
- 补入键值回查的最小样例、评测维度、错误分层、状态和服务成本指标，以及可用于资深工程面试的回答。

## 文件

- 正文：`book-21-transformer-architecture-evolution/chapters/14-Transformer归纳偏置与状态记忆.md`
- 研究证据：`research/book-21-transformer-architecture-evolution/transformer-inductive-bias-state-memory-practical-evidence-2026-12-07.md`
- 本记录：`progress/book-21-transformer-architecture-evolution/chapter-14-beginner-practical-refinement-2026-12-07.md`

## 验收状态

- 正文段落和章节编号：已完成，保持 14.1–14.6。
- 静态检查通过：14.1–14.6 共 6 节；14 个 Markdown 链接，其中 7 个本地链接全部存在；6 条代码围栏闭合；1 处 math 围栏，行内 `$` 成对；`git diff --check` 通过。
- Markdown / PDF 公式视觉渲染：未执行；本章含一处展示公式。
- 自动化测试和 PDF 构建：未执行。

## 后续

继续审阅第 15 章及后续章节；不依照旧 progress 记录决定是否修改章节。
