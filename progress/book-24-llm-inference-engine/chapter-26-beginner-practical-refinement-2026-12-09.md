# 第二十六章初学者实战化精修记录

日期：2026-12-09

## 修改文件

- 正文直接替换：`book-24-llm-inference-engine/chapters/26-sglang解决什么问题.md`
- 本章研究证据：`research/book-24-llm-inference-engine/book24-sglang-problem-framing-evidence-2026-12-09.md`

## 修订目标与处理

以合同审核的多步流程作为贯穿案例，讲清 SGLang 的研究动机、前端语言、runtime、RadixAttention、结构化输出和适用边界。旧稿把 vLLM 与 SGLang 的分工写得过于二分，也有将缓存复用与结构约束效果说得过满的表达；新版改为区分 SGLang 原始论文的研究焦点与当前产品定位，明确两者都可用于生产 serving，具体能力和收益按版本及 workload 对照。

采用业务步骤表、API/前端/runtime 对比表、共享前缀分支示意表、结构化输出验收项、证据边界表和面试问答组合讲解。说明 RadixAttention 的核心是按前缀复用 KV cache；实际收益取决于 token 前缀、缓存命中、可用 KV 空间和 decode 占比。Structured generation 约束格式，不保证字段语义正确。无公式和代码示例。

## 锚点与校验

- 正文保留原章节 26.0 至 26.20 全部 21 个二级标题，文字与顺序完全匹配。
- 22 个链接均可解析；唯一本地链接指向本章研究证据记录。
- 未使用代码围栏或数学公式标记；无行尾空格。
- `git diff --check` 通过。
- 未运行测试、推理、基准或 PDF 构建。
