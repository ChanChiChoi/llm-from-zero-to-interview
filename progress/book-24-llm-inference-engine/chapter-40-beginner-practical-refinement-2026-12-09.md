# Book24 第 40 章精修记录（2026-12-09）

## 目标与范围

按本次精修核心，面向初学者用请求过程讲多级 KV Cache 的容量、恢复路径、成本、正确性和安全边界，达到能与资深项目工程师讨论设计与排障的实战程度。直接替换原章节正文，保留大纲 37 个小节锚点。

## 改动

- 将 GPU、CPU、SSD/NVMe、远端层级改写为容量、访问路径和工程用途的比较；说明速度排序依赖实际拓扑。
- 用假设配置做 KV 空间的手算例子，标注忽略项，不把示例当成模型通用值。
- 把 recompute 明确为 miss/取回不划算时的回退路径，而非存储层。
- 重写 offload、swap、remote cache 的区别，增加命中后的恢复、就绪、引用、淘汰和失败路径。
- 加强 Prefix Cache block 边界、PD 交接与长期缓存的区别、Prefill 分块增量写入的条件。
- 调整缓存正确性条件，说明布局可转换与否依赖 connector；增加跨租户计时侧信道、cache salt 限制、量化与无损压缩区别。
- 将旧稿中的配置名和简单驱逐公式替换为可测量的请求级成本判断、观测指标、调参步骤和面试回答。

## 研究与验证

- 新建研究记录：research/book-24-llm-inference-engine/book24-multilevel-kv-cache-evidence-2026-12-09.md。
- 参考 PagedAttention、vLLM v0.34.0 offloading 文档、vLLM Prefix Cache 与 security 文档、SGLang HiCache、LMCache 和 Transformers KV Cache 文档；来源版本、证据边界与未验证项见研究记录。
- 仅进行静态文档检查：大纲锚点、代码围栏、链接和 diff 格式。未运行测试、服务或 benchmark；本章没有数学公式排版块。
