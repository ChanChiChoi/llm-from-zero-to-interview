# KV Cache 迁移、共享和路由：资料核验与证据边界

检索日期：2026-12-09

## 资料与发现

### PagedAttention

- 来源版本：SOSP 2023 论文，原始论文页面。
- 来源：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)。
- 证据等级：A，同行评审会议论文/原始方法资料。
- 论文说明 KV cache 被分为固定 token 数的 blocks，blocks 不要求物理连续；内存管理可按 block 分配，并支持跨请求的 cache sharing。
- 这支持 paged block 和 block-level sharing 的概念解释，不意味着所有 serving engine 都使用相同页表、block size 或 allocator。

### TensorRT-LLM KV cache 与传输文档

- 来源版本：KV cache 文档为滚动官方文档；传输实现文档 URL 固定在 1.4.0rc2，页面记录于 2026-10-26 更新并显示 commit b96ba43。
- 来源：[KV Cache](https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html#kv-cache)，[Introduction to KV Cache Transmission](https://nvidia.github.io/TensorRT-LLM/1.4.0rc2/developer-guide/kv-transfer.html)。
- 证据等级：A，官方一手技术文档与指定版本实现说明。
- KV cache 文档展示每层 K/V、连续与 paged cache、量化及 cyclic/window cache 等实现差别；传输说明展示控制面和数据面分离、metadata/page table、rank/layout mapping、完成确认、版本匹配及 cancellation/lifecycle 的限制。
- 不能将该 release 的 NIXL 行为、页表字段或限制推广为其他 connector 的必然设计。

### vLLM prefix cache 与 NIXL connector

- 来源版本：vllm-project/vllm 官方 main 文档，检索日读取；滚动文档未固定 commit。
- 来源：[Prefix caching design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md)，[NIXL connector usage](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md)。
- 证据等级：A，项目官方文档。
- Prefix cache 文档描述以 block token、父前缀和额外身份信息建立 cache key，并示例引用计数和淘汰队列；多模态、adapter 和 tenant salt 可参与 cache identity。
- NIXL 文档将一部分异构 KV layout 能力标为 experimental；其 transfer metrics 能区分提交耗时、数据传输耗时、payload bytes、descriptor 数、失败及过期 KV。
- 这些字段、名称和支持状态仅适用于对应版本/connector，不能作为所有 serving engine 的固定接口。

### SGLang Router 与 PD 文档

- 来源版本：sgl-project/sglang 文档和 sgl-router README 的 main 分支，检索日读取；未固定 commit。
- 来源：[PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)，[sgl-router README](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md)。
- 证据等级：A，项目官方一手文档。
- 文档展示 PD 下阶段角色、Decode capacity/KV usage admission，以及 cache-aware 路由偏好前缀持有者并按负载/admission 回退的当前实现边界。
- 这些策略的默认值、适用阶段和参数会随 release 改变，不能把缓存命中优先或某阈值写成所有系统通用规则。

### Mooncake

- 来源版本：FAST 2025 论文和 Mooncake 官方 main 文档；另参考作者团队后续系统论文页面。
- 来源：[FAST 2025 paper page](https://www.usenix.org/conference/fast25/presentation/qin)，[system paper PDF](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf)，[Mooncake README](https://github.com/kvcache-ai/Mooncake)。
- 证据等级：A，同行评审论文、作者团队论文和官方项目文档。
- 论文描述 KV cache pool、Prefill/Decode 配对、KV-aware scheduling、热块复制/冷块换出；后续系统论文描述按 chunk/layer 处理 Prefill 并持续向 Decode 传 KV。
- 这些是 Mooncake 系统的设计，不代表所有 PD 实现都采用远端共享存储、分层缓存或 compute-transfer overlap。
- 仓库 README 中有特定 RoCE 拓扑和 payload 下的带宽展示；正文没有把这些数字外推为一般性能。

### prefix cache 多租户风险

- 来源版本：vLLM 官方 security/prefix-cache 文档 main，及 NVIDIA Technical Blog 页面；滚动文档未固定 commit。
- 来源：[vLLM security guidance](https://github.com/vllm-project/vllm/blob/main/docs/usage/security.md#prefix-cache-timing-side-channel-mitigation-cache-salting)，[NVIDIA KV cache security blog](https://developer.nvidia.com/blog/structuring-applications-to-secure-the-kv-cache/)。
- 证据等级：A，项目官方安全说明；NVIDIA 工程博客用于风险场景说明。
- 资料说明 prefix hit/miss 延迟可形成 timing side channel；vLLM 的 cache_salt 可限制不同 salt 间的 prefix reuse，但文档明确说明它不是完整 tenant isolation。
- 不据此断言所有多租户部署都可被利用，风险受服务流量、请求可控性和观测噪声影响。

## 未验证边界

- 本次未启动任何 serving engine、connector、RDMA/NVLink/NIXL/Mooncake 或 KV service。
- KV 大小公式仅针对普通全注意力 Transformer 的原始全模型估算；未测量 TP 下的 per-rank 占用、allocator/page alignment、staging buffers 或特殊 attention 模型。
- 未测量本项目硬件上的迁移延迟、远端读取 TPOT、重算成本、cache hit rate、eviction 行为或多租户 side-channel。
- SGLang main、vLLM main 及 Mooncake main 都是滚动文档；部署前应固定并检查具体 release/commit。
