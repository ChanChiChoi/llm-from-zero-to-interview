# Book24 第 40 章研究证据：多级 KV Cache

检索日期：2026-12-09。研究范围包括 GPU/CPU/SSD/远端 KV 层级、offload 与恢复、Prefix Cache、成本判断、数据正确性、租户隔离和 KV 量化。来源版本、能支持的结论与边界如下。

## 来源与证据等级

| 来源 | 类型与版本 | 可支持的结论 | 证据边界 |
|---|---|---|---|
| [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | SOSP 2023 论文 | KV 容量随请求动态增长，分页管理支持块级分配与共享，容量和碎片会限制并发 | 主要讨论 GPU KV 管理，不定义 SSD/远端层的通用语义 |
| [vLLM KV Offloading Usage Guide](https://docs.vllm.ai/en/v0.34.0/features/kv_offloading_usage/) | vLLM v0.34.0 官方文档 | OffloadingConnector 的 CPU 主层、可选次级层、按需恢复、块级传输和策略接口；不同次级层的 staging 路径 | 仅代表 v0.34.0 的功能、限制和术语 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) | vLLM stable 滚动文档，检索于 2026-12-09 | 前缀缓存按 token/block 组织；文档描述最长完整 block 前缀复用边界 | stable 持续变化，不能推广到其他框架的边界策略 |
| [SGLang Hierarchical KV Caching (HiCache)](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache.mdx) | SGLang main 文档，检索于 2026-12-09 | 官方文档入口将 HiCache 定义为 GPU、CPU、storage 三层缓存能力，并链接设计、最佳实践与运行时管理 | 主分支持续变化；本文只引用高层能力，不搬用版本敏感的参数默认值 |
| [LMCache Architecture Overview](https://docs.lmcache.ai/v0.3.7/developer_guide/architecture.html) | LMCache v0.3.7 官方架构文档 | 展示 GPU、CPU、local storage、remote backend 的层级；异步写入、按需恢复和远端 connector 是一种系统设计 | 厂商/项目实现说明，不是所有 serving 引擎都采用相同路径 |
| [LMCache Welcome](https://docs.lmcache.ai/) | LMCache 当前官网文档，检索于 2026-12-09 | 当前项目列出的 CPU、SSD、Redis/Valkey、Mooncake、InfiniStore、对象存储、NIXL/GDS 等后端类别 | 支持列表和兼容性随版本变化；具体后端性能需实测 |
| [vLLM Security](https://github.com/vllm-project/vllm/blob/main/docs/usage/security.md) | vLLM main 文档，检索于 2026-12-09 | 同进程多租户缓存共享风险；cache salt 对特定前缀计时侧信道的作用与限制；缓存目录和跨节点通信安全说明 | 主分支滚动文档；安全配置应按部署版本核对 |
| [Transformers KV Cache Strategies](https://huggingface.co/docs/transformers/main/kv_cache) | Transformers main 文档，检索于 2026-12-09 | QuantizedCache 通过更低精度减少 KV 内存，并可能在短上下文下增加延迟 | 仅支持该文档所列 Transformers 实现；量化质量和性能要按模型验证 |

## 证据判断

1. **多级层次是多种系统设计，不是固定硬件性能表。** vLLM、SGLang、LMCache 将各自层级和后端分开定义。正文只用“通常”描述访问特征，并要求测拓扑、有效带宽和排队。
2. **Cache hit 不代表 GPU 立即可用。** vLLM 文档描述 offload 层命中后按需恢复；LMCache 文档展示从 CPU/存储取回再注入引擎的路径。正文区分索引命中、恢复完成和实际省下计算。
3. **Recompute 是回退策略，不是储存层。** 这是系统分类上的判断，正文将它与 GPU/CPU/SSD/remote 存储层分开说明。
4. **块边界是实现语义。** vLLM stable 文档说明其 Prefix Cache 使用完整 block 前缀；正文不外推成所有引擎必须只缓存完整块。
5. **正确性不能只用 prompt 文本哈希概括。** Paged KV 是模型状态；正文把有效 token、模型/adapter/attention 配置、格式和权限列为复用检查项，并明确布局转换能力依 connector 而异，不声称所有拓扑必须完全相同。
6. **命中策略需要成本和容量信息。** 官方 offload 文档体现了主层、次级层、恢复、容量和 eviction policy 的协调；正文将有效传输、排队、目标空间、重算和 SLO 放到同一次决策中。
7. **安全隔离需要部署层责任。** vLLM 文档明确 cache salt 不构成完整进程/部署隔离；正文避免把哈希或盐值当作替代认证、授权和独立实例的方案。
8. **量化与压缩不可混用。** Transformers 文档说明 KV 量化使用低精度并存在延迟权衡；正文分开讨论数值量化和无损压缩。

## 未验证边界

- 未针对本仓库的任何模型、GPU、缓存后端或请求负载运行容量 benchmark 或延迟对比；示例中的 32 层、8 KV heads、head dimension 128、BF16 和 20 GiB/s 均为明确标注的教学假设。
- 未核验 vLLM、SGLang、LMCache 所有 release 之间的配置、存储格式和 backend 兼容矩阵。
- 远端 cache 是否快于 recompute 必须按部署流量测量；论文、文档和目录不能替代现场网络及队列数据。
- 多租户风险模型和加密/审计要求需结合具体平台边界；本章给出工程检查项，不替代组织安全设计。
