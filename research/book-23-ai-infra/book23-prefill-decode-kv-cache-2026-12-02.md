# 第23册第28章研究记录：Prefill、Decode、KV Cache 与推理资源画像

核对日期：2026-12-02
范围：支撑章节正文中的机制、指标口径、容量估算和当前实现状态；不把单一框架行为写成行业通用规范。

## 证据与可支持主张

| 来源 | 证据类型 | 本章采用内容 | 适用边界 |
| --- | --- | --- | --- |
| [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/) | 官方运行时文档 | vLLM 区分队列、Prefill、Decode、TTFT、ITL、请求级 TPOT、KV Cache 使用率等指标 | 指标名、采样和定义与 vLLM 版本有关；不代表其他 runtime 同名指标 |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | 官方基准工具文档 | 客户端 TTFT 为发送请求到首个流式输出；ITL 是相邻流事件间隔；TPOT 是请求级计算，N≤1 时需特殊处理 | 工具的测量点和统计权重不应与服务端指标混用 |
| [PagedAttention 原始论文](https://arxiv.org/abs/2309.06180) | 原始研究论文 | KV blocks、非连续物理块映射与跨请求共享的设计动机 | 论文实验不外推为当前所有模型/硬件的性能或容量承诺 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) | 官方实现文档 | 复用共享输入前缀的 KV blocks、分配/释放/驱逐流程及 cache salt 隔离能力 | 前缀粒度、hash、驱逐及隔离方式与具体版本有关；平台仍需建立可信授权边界 |
| [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/) | 官方实现文档 | 当前文档标为 experimental；目标包括 TTFT 与 ITL 分别调节，文档说明分离本身不提高吞吐 | 当前版本的 connector、硬件和拓扑能力必须复核；不能泛化为永久产品状态 |
| [TensorRT-LLM Backend model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html) | 官方后端配置文档 | 配置项覆盖 KV Cache 复用与 host memory 等能力 | 只证明该后端接口存在，不保证任意模型、版本或负载下的收益 |
| [SGLang 官方文档](https://sgl-project.github.io/) | 官方 runtime 文档 | SGLang 以 RadixAttention、prefix caching 和多 GPU serving 为其能力描述 | 定位说明不是跨框架 benchmark 或通用 API 语义 |
| [vLLM KV Offloading Guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) | 官方运行时指南 | 当前接口支持把 KV block 转移到 host/其他存储层，能力依设备与 connector 而定 | 额外容量伴随传输和配置成本，不能直接推断延迟或成本收益 |

## 容量估算方法

标准显式注意力 KV 张量按 token 计量，可由 K/V 两份状态、注意力层数、KV head 数、head dimension 与元素字节数相乘得到：

~~~math
M_{\mathrm{KV}}\approx2L_{\mathrm{attn}}TH_{\mathrm{KV}}d_hb
~~~

这是从张量形状得到的数量级估算，不含 block padding、页表/元数据、状态复用、设备分片/复制、workspace 和模型专用缓存结构。当前章节使用 32 层、8 KV heads、128 head dimension、2 bytes、4096 tokens 的透明算术例子，结果为每请求约 512 MiB；该值标注为理论张量量而非设备实测。

## 需要保持的边界

1. Prefill 通常处理未命中的输入，Decode 通常逐 token 生成；实际瓶颈需按模型、硬件、并发和运行时测量。
2. 客户端 latency 与 runtime 内部 phase metrics 的起止点不同，不能直接互换。
3. PagedAttention 主要涉及 KV 状态分页管理，不减少模型注意力计算本身；Prefix Cache 对没有可复用共享前缀的请求无收益。
4. 长上下文、低精度缓存、异构注意力、MLA/递归状态和 KV offload 会改变简单估算或资源成本。
5. 相同 QPS 不代表相同 token 吞吐、上下文驻留或缓存压力。
6. Prefill/Decode 分离的性能需根据 KV 传输、网络拓扑和目标 SLO 实测；当前 vLLM 文档警示分离本身不提升吞吐。
7. 多租户缓存共享应绑定可信租户/权限域与模型身份；不能将 cache key 或盐值视为完整认证授权系统。
