# 第 15 章面向小白与工程面试的精修记录

## 本轮目标

围绕写作规范 02 的讲解锚点，保留章节关于流式输入、流式输出和在线服务的中心内容，把术语落到首 token 等待、生成中停顿、分段输入和混合负载的排查过程。正文直接更新原章节，维持 15.1–15.6。

## 完成内容

- 用语音助手的分段输入、流式显示和并发请求解释三种“流式”。
- 补充 request → queue/tokenize → prefill → 首 token → decode → 完成的时间线。
- 解释 TTFT、ITL、TPOT 和请求延迟的计量口径差异，避免把平均值当作同一类指标。
- 用 prefill/decode 阶段和症状对照，让读者能区分模型计算、长上下文读取与服务排队假设。
- 把输入到达未完成时的读写策略、chunk 约定、状态复用和输出修订写成待验证的工程决策。
- 保留 Orca、Sarathi-Serve 作为 runtime 调度案例，明确它们不改变自回归依赖；移除旧版 runtime 参数表述。
- 增加短长输入、短长输出、混合并发、突发和取消的压测组合，以及可用于资深工程面试的排查回答。

## 文件

- 正文：`book-21-transformer-architecture-evolution/chapters/15-Transformer流式在线与低延迟局限.md`
- 研究证据：`research/book-21-transformer-architecture-evolution/transformer-streaming-online-latency-practical-evidence-2026-12-07.md`
- 本记录：`progress/book-21-transformer-architecture-evolution/chapter-15-beginner-practical-refinement-2026-12-07.md`

## 验收状态

- 正文章节组织和主体：已完成，保持 15.1–15.6。
- 静态检查通过：15.1–15.6 共 6 节；12 个 Markdown 链接，其中 6 个本地链接全部存在；本章无代码围栏和公式；正文与研究/进度记录无尾随空格；`git diff --check` 通过。
- 本章没有公式；Markdown/PDF 构建未执行。
- 自动化测试和 PDF 构建：未执行。

## 后续

继续按顺序审阅第 16 章及后续章节，不依据旧 progress 记录决定跳过。
