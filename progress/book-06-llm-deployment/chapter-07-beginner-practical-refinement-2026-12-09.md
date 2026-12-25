# 第七章《量化与模型压缩》讲解方式精修（2026-12-09）

## 本次范围

按本轮精修目标通读全章。保留“24 GiB GPU 上部署 7B 长上下文知识助手”的主场景、显存账本、先手算再写公式的教学顺序、GPTQ/AWQ/SmoothQuant/KV 方法比较、质量评估与发布门槛，以及长上下文决策案例。

## 修改

- 重写第 15 节量化 demo：删去重复演示已在正文手算过的 activation INT8、SmoothQuant 和退化输入处理；保留一个紧凑的 per-tensor 与 group-wise INT4 对照，以及 7B 权重/scale 存储估算。
- 在 weight-only 部署路径补入当前 vLLM activation-kernel 缺失时可能从 W8A8 fallback 至 W8A16 的实例，提示读者检查 warning、实际 kernel 和版本语义。
- 更新 TensorRT-LLM KV 压缩段落的查阅日期、GPU compute capability 和方法额外条件；继续区分活跃 KV、冷页表示和 token retention。

## 验收记录

- 与基线相比，全部 35 个章节标题保持一致。
- Markdown 代码围栏数量平衡，`git diff --check` 通过。
- Python 示例静态审阅，未运行；未运行测试、构建或 benchmark。
- 研究来源与边界记录在 `research/book-06-llm-deployment/book-06-quantization-runtime-paths-2026-12-09.md`。
