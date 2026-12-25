# 第 22 章精修记录：vLLM worker、executor 和 engine 架构

日期：2026-12-08

## 本次处理

- 直接重写 `book-24-llm-inference-engine/chapters/22-vllm-worker-executor-engine架构.md`，保留 02a 定义的 22.0–22.22 锚点。
- 把 Scheduler（决定本轮工作）、Executor（派发执行）、Worker（设备执行）和 Model Runner（准备模型工作）分开讲清，并特别说明职责边界不等于固定进程边界。
- 通过单轮 B-decode/C-prefill 路径和 TP/PP/DP 对照，解释调度计划如何抵达 GPU、结果如何返回，以及缺少 worker 时为什么不能接受局部输出。
- 补充 CPU 调度链、启动 warmup 和执行组故障排查；`2 + N` 物理核仅标为 vLLM v0.32.0 文档中的部署基线。
- 来源与版本边界见 `research/book-24-llm-inference-engine/book24-worker-executor-engine-evidence-2026-12-08.md`。

## 静态核对

- 本章 23 个锚点与 02a 一致；3 个本地章节链接均指向原章节文件。
- 无 TeX 公式、代码围栏或行尾空白；`git diff --check` 通过。
- 未运行测试、代码、推理、benchmark 或 PDF 构建。

## 后续

继续按 02a 顺序检查第 23 章；不根据旧 `progress/` 记录决定跳过章节。
