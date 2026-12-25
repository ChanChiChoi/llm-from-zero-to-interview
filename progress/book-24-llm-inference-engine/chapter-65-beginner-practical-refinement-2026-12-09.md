# 第 65 章精修记录

## 本次处理

- 直接替换 `book-24-llm-inference-engine/chapters/65-acceptance-length与推测收益.md`，保留大纲 65.0–65.12 全部正文锚点。
- 先用 4 个候选、接受 2 个的例子区分 K、A、draft-token 接受率、每轮推进长度和实际提交 token；再讲成本、分布、请求类型与端到端指标。
- 移除原先开篇的公式推导，改用目标请求成本表、分布对照和评测步骤讲解；说明 vLLM 字段是实现示例，EOS/stop、stream chunk 和 release 都可能影响统计口径。
- 新增 `research/book-24-llm-inference-engine/book24-acceptance-length-metrics-evidence-2026-12-09.md`，记录 vLLM 当前 per-request 指标、benchmark 的 TTFT/ITL/TPOT 定义和 EOS 统计边界。

## 静态核对

- 正文标题锚点与大纲逐项核对。
- 检查代码围栏、公式定界符、研究记录链接和空白格式。
- 未运行测试、PDF 构建、runtime 或 benchmark。

## 后续

- 继续精修第 66 章及后续章节，维持小白、工程实战和资深工程师面试的核心目标。
