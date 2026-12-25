# 第 29 章 SGLang Scheduler 设计：面向小白的实战精修

日期：2026-12-09  
目标文件：`book-24-llm-inference-engine/chapters/29-sglang-scheduler设计.md`

## 本次修改

- 直接重写原章节正文，保留 29.0–29.28 共 29 个二级标题及顺序。
- 以并发退换货助手为例，沿等待、prefill、decode、KV 使用、完成/取消解释 Scheduler 的工作；把 token、请求数和 KV 容量作为不同的容量视角。
- 将教学伪代码改为值班检查单，补充队列增长、TTFT、后续 token 延迟和 KV retraction 的排查路径。
- 将 Decode-first、prefill 配额和 cache-aware admission 写成策略选项，避免宣称它们是所有 SGLang 版本固定的默认行为；区分教学 budget 与具体命令行参数。
- 新增技术事实与版本边界记录：`research/book-24-llm-inference-engine/book24-sglang-scheduler-evidence-2026-12-09.md`。

## 验收

- 与 `HEAD` 原章节比对，29 个 H2 标题完全一致、顺序一致。
- Markdown 代码围栏成对；无公式分隔符、无行尾空白。
- 章节 7 个 Markdown 链接中，唯一的本地链接指向已存在的研究证据文件。
- `git diff --check -- book-24-llm-inference-engine/chapters/29-sglang-scheduler设计.md` 通过。
- 未运行测试、推理、基准测试或 PDF 构建。

## 资料边界

官方文档与 SGLang 当前主分支源码于 2026-12-09 核对。参数和调度策略列表会变化；章节没有把单一策略或特定调优数值写成通用默认值。
