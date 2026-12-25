# 第23册第28章交接：Prefill、Decode、KV Cache 与推理资源画像

日期：2026-12-02

## 完成内容

- 按本册平台工程定位重写章节：解释请求阶段、TTFT/ITL/TPOT、KV 容量估算、请求画像、长上下文/多租户治理和容量评估。
- 以常规注意力 KV 张量公式给出可复算算例，并明确公式对 MLA、递归状态、滑动窗口及张量并行布局的限制。
- 补充 Prefix Cache 的收益边界与可信隔离要求；说明 Prefill/Decode 分离的当前实验状态和传输代价。
- 删除旧稿任意准入门槛、未说明口径的审计覆盖率公式和大型演示审计程序。
- 新建本章章节契约与研究证据记录；未修改目录标题、plan.md、PDF 或其他册。

## 依据

详见 [本章研究记录](../../research/book-23-ai-infra/book23-prefill-decode-kv-cache-2026-12-02.md)。主要核对来源包括 vLLM 指标、基准和缓存文档、PagedAttention 原始论文、NVIDIA TensorRT-LLM 配置、SGLang 官方文档。

## 验收

- 章节、契约、研究记录和本交接的静态 Markdown、链接、代码围栏检查通过。
- 定向 git diff --check 通过。
- 未运行测试、示例或 PDF 构建。
