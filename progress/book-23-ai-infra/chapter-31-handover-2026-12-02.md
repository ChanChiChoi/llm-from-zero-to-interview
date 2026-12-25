# 第23册第31章交接：缓存体系

日期：2026-12-02

## 完成内容

- 重写 Prompt/Prefix Cache、请求内 KV Cache、语义缓存和精确结果缓存的对象、生命周期和命中语义。
- 补充可信权限过滤、tenant namespace、数据/模型版本、主动失效、purge、streaming、随机性和缓存故障旁路。
- 引入按缓存层观测 saved tokens、真实费用、延迟、质量和误命中风险的评估方式。
- 删除旧稿中固定缓存阈值、收益/覆盖率审计公式、大型玩具缓存 demo 与虚构数值输出。
- 新建本章章节契约与研究证据记录；未修改目录标题、plan.md、PDF 或其他册。

## 依据

详见 [本章研究记录](../../research/book-23-ai-infra/book23-cache-system-2026-12-02.md)，来源包括 OpenAI Prompt Caching、vLLM Prefix/KV 文档、NVIDIA TensorRT-LLM 配置和 Redis semantic cache 官方资料。

## 验收

- 章节、契约、研究记录和本交接的静态 Markdown、链接、围栏检查通过。
- 定向 git diff --check 通过。
- 未运行测试、示例或 PDF 构建。
