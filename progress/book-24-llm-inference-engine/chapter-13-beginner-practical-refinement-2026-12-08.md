# 第 13 章：token streaming 精修

## 范围与写作目标

- 直接重写原文件 `book-24-llm-inference-engine/chapters/13-实现token-streaming.md`，保持当前 02a 的 22 个二级标题及顺序。
- 围绕一次请求的实际数据路径讲解：prefill/decode token → RequestState → 增量解码与 stop buffer → 有界 event queue → API/SSE 消费者；断连沿相反方向通知 engine。
- 面向初学者先讲对象和因果，再用完整请求路径、代码接口、指标计时点和故障情形支撑工程讨论。

## 原稿断点与本轮处理

- 原稿开篇用指标术语和一般结论带过 streaming 的实际数据流；示例中单 token decode、字符串差分、SSE、队列和取消之间没有稳定契约。
- 示例沿用与第十二章不一致的 `next_token_ids`、`now()` 和 request 状态接口；已改为围绕 `RequestState.output_ids`、`append_token`、`stream_queue` 与取消 Event 说明集成点。
- 加入 append-only 假设检查、stop-string 暂存、bounded queue 满队列策略、`http.disconnect` 到 engine cancellation 的责任边界；明确哪些代码仅是教学骨架。
- 说明 event interval 与 token TPOT 不是天然相同指标，并区分 token 采样、文本增量、队列、服务端写出和客户端接收时间。
- 章节结尾自然衔接第十四章 HTTP API；本章不提前实现完整 server。

## 本轮研究

- 核对 Hugging Face Streamer 当前文档、WHATWG SSE 标准、Python Queue 文档和 OpenAI streaming API 文档。
- 核对 vLLM v0.18.1 async engine 对请求输出队列和断连 abort 的实现示例，以及 v0.21.0 disconnect cancellation helper。
- 阅读 Fireworks 公开 SSE 工程复盘与 LLM/VLM serving 课程讲义，补充代理缓冲、idle timeout、慢消费者与取消路径的实践讲解；案例只在报告条件内使用。
- 证据边界与未验证项已记入 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“token streaming、SSE、取消与 backpressure”一节。

## 校验与遗留项

- 章节 22 个二级标题与当前 02a 大纲逐项一致。
- Markdown fenced code block 标记共 36 个，成对；三个块级公式的源码与上下文已检查。
- `git diff --check` 通过；未发现遗留的 `next_token_ids`、裸 `now()` 或 patch 前缀。
- 未运行测试、代码、模型、代理、负载、benchmark 或 PDF 构建。
- 公式源码已检查，GitHub/PDF 实际公式渲染尚未确认；按模块 05，公式渲染门禁未完成。
- tokenizer、队列满、stop sequence、HTTP disconnect 与真实服务链均未实测；所有实现代码保持“静态审阅，未运行”。
