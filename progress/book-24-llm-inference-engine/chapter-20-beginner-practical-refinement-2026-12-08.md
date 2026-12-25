# 第 20 章精修记录：vLLM 请求调度流程

日期：2026-12-08

## 本次处理

- 直接重写 `book-24-llm-inference-engine/chapters/20-vllm请求调度流程.md`，保留 02a 定义的 20.0–20.22 锚点。
- 将 API / 输入处理 / engine / scheduler / KV 管理 / 执行 / 输出组织为职责图景，并说明实际类名和进程边界会随入口与版本变化。
- 用一个 prompt 为 10 tokens、最多生成 4 tokens、block size 为 4 的请求轨迹串起等待、prefill、首 token、decode、扩展 block 和清理。
- 补充 stop string 反馈、streaming 事件、请求取消和阶段化观测的工程说明；vLLM v0.32.0 的输出处理与指标细节仅作为版本化例证。
- 研究事实及边界见 `research/book-24-llm-inference-engine/book24-request-scheduling-flow-evidence-2026-12-08.md`。

## 静态核对

- 章节锚点与对应 02a 大纲一致：23 个标题。
- 源码无 TeX 公式和可执行代码示例；请求轨迹中的 block 数按明确的教学假设手工核对。
- 本章 23 个标题锚点与 02a 一致；本地 Markdown 链接核对无误；无 TeX 公式和代码围栏；`git diff --check` 通过。
- 未运行测试、代码、推理、benchmark 或 PDF 构建。

## 后续

继续按 02a 顺序检查第 21 章；不以旧 `progress/` 记录判定跳过章节。
