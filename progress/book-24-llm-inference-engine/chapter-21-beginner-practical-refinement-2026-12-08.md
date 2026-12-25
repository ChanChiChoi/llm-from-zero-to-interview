# 第 21 章精修记录：vLLM memory management

日期：2026-12-08

## 本次处理

- 直接重写 `book-24-llm-inference-engine/chapters/21-vllm-memory-management.md`，保留 02a 定义的 21.0–21.20 锚点。
- 将显存划分、block pool、block table、free queue、prefix cache、引用计数、eviction、preemption/recompute、CPU offload 和 hybrid cache 串成一条容量管理路径。
- 用企业助手共享 prompt 前缀的场景解释复用，用 waiting、cache 满和 preemption 场景解释容量压力。
- 移除了原文的推导公式和代码片段；明确 chunked prefill 控制单轮工作量，本身不减少 full attention 请求需要保留的 KV；参数说明和 vLLM V1 默认策略均限制到 v0.32.0。
- 研究来源、证据等级和版本边界见 `research/book-24-llm-inference-engine/book24-memory-management-evidence-2026-12-08.md`。

## 静态核对

- 章节锚点与对应 02a 大纲一致：21 个标题。
- 21.19 练习手工核对：block size 4 下，12/20/30 tokens 分别对应 3/5/8 blocks，总计 16 blocks。
- 章节无 TeX 公式和代码围栏；按写作规范完成本地链接、标题锚点及 diff 格式检查。
- 未运行测试、代码、推理、benchmark 或 PDF 构建。

## 后续

继续按 02a 顺序检查第 22 章；不以旧 `progress/` 记录决定是否跳过正文。
