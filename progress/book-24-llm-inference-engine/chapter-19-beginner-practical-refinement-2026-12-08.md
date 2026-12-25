# 第 19 章精修记录：Continuous Batching 与 iteration-level scheduling

日期：2026-12-08

## 本次处理

- 直接重写 `book-24-llm-inference-engine/chapters/19-continuous-batching与iteration-level-scheduling.md`，保留 02a 定义的 19.0–19.19 锚点。
- 以 A/B/C 请求流转展开：固定 batch 的等待问题、每轮重新调度、token 与 KV 双预算、资源检查和状态提交。
- 用 block size 4、token budget 5 的手工账本解释分块 prefill 与 decode 同轮安排。明确这是按增量申请 KV block 的教学假设，实际系统的预留时机可能不同。
- 增加 prefill 与 decode 的延迟权衡、队列公平性、TTFT/TPOT 排查和面试回答；没有把某个框架或版本的策略泛化为行业统一做法。
- 本章依据 2026-12-08 的一手研究与 vLLM v0.32.0 官方文档完成研究，证据及边界记录见 `research/book-24-llm-inference-engine/book24-continuous-batching-evidence-2026-12-08.md`。

## 静态核对

- 章节锚点与对应 02a 大纲一致：20 个标题。
- 本地 Markdown 链接：1 个，目标存在；代码围栏配对；未使用 TeX 公式。
- `git diff --check` 通过。
- 未运行测试、代码、推理、benchmark 或 PDF 构建。

## 后续

按 02a 顺序继续检查第 20 章；旧 `progress/` 记录不用于决定章节是否需要修改。
