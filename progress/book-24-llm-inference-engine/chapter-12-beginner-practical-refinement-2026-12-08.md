# 第 12 章：请求队列与简单 scheduler 精修

## 范围与写作目标

- 直接重写原章节 `book-24-llm-inference-engine/chapters/12-实现请求队列和简单scheduler.md`，保持 02a 当前标题、顺序与中心思想。
- 核心读者目标：零基础读者能沿请求状态理解队列、准入、prefill、decode、完成通知与 cache group 清理，并能讨论实现边界和调度取舍。
- 本轮采用中心不变重写；没有用旧 progress 决定章节跳过范围。

## 原稿断点与本轮处理

- 原文接口与第十、十一章的 `RequestState`、`first_token_ids`、cache 行选择及 decode 状态衔接不一致，调度循环不能形成可追踪的完整执行路径。
- 重新组织为 A/B/C 生命周期主线，先讲调度现场和对象关系，再引入测量点、状态代码和 budget 决策。
- 用固定 `DecodeGroup` 保留 prefill batch 的行顺序；新请求独立 prefill，finished 行保留为 mask 为 0 的占位，整组完成后再从 engine group 列表移除。
- 教学 scheduler 明确区分 `max_running_requests` 与 `max_batched_tokens`。预算使用 dense 左 padding prefill 的矩形位置数及固定 decode group 行数，只作准入推演，不称为 GPU 显存、FLOPs 或延迟保证。
- 补充 `time.monotonic()` 计时点，说明 engine 内首 token ready 与客户端首 token 延迟的边界；说明 FIFO 队首阻塞、decode-first 饥饿风险、cache row 对齐和释放时机。
- 连接第八章 `sample_next_token`、第十章 `ModelWrapper.batched_prefill` 和第十一章 `BatchedDecodeState`、`decode_one`；代码均标注未运行。

## 本轮研究

- 浏览 USENIX Orca 论文页，核对 iteration-level scheduling 的定义；未引用论文特定实验数字作为通用收益。
- 浏览 vLLM stable 架构、scheduler API 和调优文档，核对当前 token-budget 调度、KV cache 协同、配置类别与 chunked prefill 的版本化实例。
- 阅读公开 LLM/VLM serving 课程讲义，用于核对请求生命周期讲解路线；不把讲义性能模型当作普遍引擎事实。
- 新发现、支持范围和未验证边界已写入 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“请求队列、迭代级调度与准入取舍”一节。

## 校验与遗留项

- 章节 24 个二级标题与当前 02a 大纲逐项一致。
- Markdown fenced code block 标记共 34 个，成对；四个块级公式的源码及围栏已检查。
- `git diff --check` 通过。
- 未运行测试、代码、模型、GPU、benchmark 或 PDF 构建。
- 公式源码已检查，GitHub 与 PDF 的实际公式渲染尚未确认；按模块 05，不能把公式渲染门禁标记为完成。
- 代码只做接口和状态流静态审阅，未在 Transformers v4.57.1 或具体模型上验证。
