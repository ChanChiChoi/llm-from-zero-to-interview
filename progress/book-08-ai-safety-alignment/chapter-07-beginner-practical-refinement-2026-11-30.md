# 第七章：面向初学者的实战讲解精修

## 这轮处理

- 从头检查本章的因果解释链和安全应用边界。原章已有从行为观测、表示读取、因果干预到机制假设的实践路线，因此采用局部重写和补例，没有为增加改动量而重排全章。
- 在 §3.2 用“日志里出现一个值，不代表执行路径依赖它”的工程类比引入近期 J-lens 研究。通过语言读出、内部方向干预、不同任务对照，说明 probing 与因果验证各自能回答什么。
- 将案例落到可复用的排查步骤：找候选信息、设计需要与不需要该信息的配对任务、进行受控干预、用新样本复核输出和副作用。明确结果绑定具体任务和 checkpoint，不等于生产监控或安全保证。
- 在 §15.1 添加原始论文与证据记录；在 `PAPERS.md` 的可解释性补读入口增加该论文。
- 静态核对 Grokking 列表为连续编号 1–4；demo 的 6 个标签与 6 行 feature activation 一一对应。只做静态检查，没有执行 demo。

## 证据记录

研究页面：[Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html)。论文主要报告 Claude Sonnet 4.5，并在指定的其他 Claude checkpoint 上复核部分观察；西班牙语实验用 8 段文本比较不同任务下的 J-lens 方向干预。研究记录和外推边界见 [mechanistic-interpretability-global-workspace-evidence-2026-11-30.md](../../research/book-08-ai-safety-alignment/mechanistic-interpretability-global-workspace-evidence-2026-11-30.md)。

## 静态验收

- `git diff --check` 通过。
- 检查本章 Markdown 围栏成对、内链目标存在、编号连续；feature activation 行数和标签数相同。
- 未运行 Python demo、自动化测试或 PDF 构建；公式视觉效果未检查。
