# 第二十四册第十章：面向初学者的实战精修

## 本轮范围

- 直接重写 `book-24-llm-inference-engine/chapters/10-实现batched-prefill.md` 原章节；不新建精修稿目录。
- 按当前 02a 章节契约保留 10.0–10.20 标题顺序和中心思想，不依据旧进度记录跳过章节。
- 以“初学者能画出输入、mask、logits、cache 和请求行映射”为最低理解目标，再带到吞吐、TTFT、padding、token budget 和 cache 管理的工程取舍。

## 重写决定

- 用长度为 3、5、2 的 A/B/C 三条请求贯穿左 padding 表格，随后单独对照右 padding，直接指出 `logits[:, -1, :]` 会取错位置的条件。
- 保留适用于左右 padding 的 mask gather 示例，并明确它只适用于每行非空、单侧 padding 的简单文本 batch。
- 补全 batch 输入关键路径：tokenizer 显式返回 mask、关闭静默截断、按 mask 派生 `position_ids`、为当前 padded 序列建立 `cache_position`、forward 后保持请求 ID 与 batch 行顺序对齐。
- 将请求状态和整批 `past_key_values` 分开解释，指出重排/移除 cache 行时必须同步管理所有层，避免把 batch cache 误当成每个 request 的独立 cache。
- 将 padding ratio 限定为矩形输入位置比例，不误称 FLOPs 或耗时；用长度差异算例引出分桶和 chunked prefill，同时说明 batch 对 TTFT 的权衡。
- 代码版本口径限定在 v4.57.1 中兼容这些参数的 decoder-only 单设备模型；所有代码静态审阅，未运行。

## 研究证据与边界

- 新证据已追加至 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“Batched prefill、padding 与请求行映射”部分。
- 核对 Transformers v4.57.1 tokenizer 参数、generation `position_ids` 实现与 cache 文档；Hugging Face 当前 LLM padding 教程；vLLM stable scheduler 的 token budget 与 chunked prefill 参数。
- 官方资料支持左 padding 的常见 decoder-only generation 用法，但模型 forward、位置编码、cache 布局和混合架构仍需按目标版本复核。padding ratio 是形状算术，不是实测性能结论。
- 未运行 Transformers 示例、目标模型推理、cache 行重排、GPU 显存测量或 benchmark；未验证多卡、右 padding 后续 decode、多模态及状态空间/混合模型路径。

## 静态验收

- 正文 10.0–10.20 标题与当前 02a 契约逐项一致。
- Markdown 代码围栏共 15 对；位置编号、末位置 gather、mask 语义、请求行映射和 sampler 形状已静态复读。
- 章节与研究记录的 `git diff --check` 通过；未发现多余反斜杠或行尾空白。
- 未运行测试、代码、PDF 构建或 benchmark；GitHub/PDF 的实际公式渲染尚未验证。

## 后续

- 按书内目录继续第二十四册第十一章“实现 batched decode”，保持面向小白、先走通一轮实际执行、再进入故障边界和工程面试判断的目标。
