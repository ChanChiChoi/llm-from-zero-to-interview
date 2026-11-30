# 第十章：面向初学者的实战讲解精修

## 本轮处理

- 完整阅读本章正文，并按“故障现象—数据路径—证据定位—对应修复—回归范围”复核讲解顺序。
- 在开篇加入虚构的跨租户信息暴露工单，用检索/工具上下文、无检索模型复现、原始 trace/日志三类证据区分 RAG 权限、潜在参数记忆和留存控制问题；补充可用于面试或故障评审的回答顺序。
- 本章的风险、DP-SGD 和文本水印公式均在任务、变量或示例之后出现；保留现有跨租户 RAG、微调数据、内容溯源案例和审计 demo，避免重复重写已经具备操作路径的段落。
- 复核当前研究来源：Extractable Memorization 为 arXiv v2（2026-09-25）；AI Watermark Evidence 仍为 v1；官方 C2PA 2.5 规范页和 Anthropic 2026-09-01 更新的产品说明与正文范围相符。版本状态和适用边界已记录在 `research/privacy-memorization-watermark-evidence-2026-11-03.md`。
- demo 保持静态审阅状态；本轮没有执行 Python、自动化测试或 PDF 构建。

## 静态验收

- `git diff --check` 通过。
- 本章 fenced code block 共 50 个起始/结束标记，数量为偶数；第九、十一章的本地交叉链接目标存在。
- 未执行 Python demo、自动化测试或 PDF 构建；未检查 PDF 视觉效果。
