# 第六册第 3 章：KV Cache 与内存管理研究证据（2026-12-09）

## 研究问题

核对 KV 状态的基本容量口径、分页分配、K/V 量化和可复用前缀的工程边界；补充普通前缀缓存无法复用非前缀检索内容的研究方向。章节中的请求长度、GPU 账本和内存审计输出均为教学假设。

## 核心证据

1. **分页分配改变的是状态如何落入显存，不会改变模型看到的 token 顺序。** PagedAttention 原论文描述了逻辑 KV block 到物理 block 的映射、按需申请、尾 block 浪费、共享和回收。论文报告的吞吐提升绑定论文硬件、模型和 workload，不作为本章容量或性能承诺。  
   来源：[PagedAttention 原论文](https://arxiv.org/abs/2309.06180)

2. **KIVI 研究了 K 与 V 使用不同量化轴的方案。** 论文在特定模型分布中观察到 K channel outlier，提出 K per-channel、V per-token 的 2-bit 量化，并使用高精度残留区处理在线到达的新 token。其质量、batch 和吞吐结果绑定论文模型、A100、任务及系统实现。  
   来源：[KIVI 原论文](https://arxiv.org/abs/2402.02750)

3. **runtime 接口不能从论文算法直接推断。** vLLM 当前稳定版量化 cache 文档列出 FP8 per-tensor 与 per-attention-head 路径；per-head 路径有 backend 和校准条件，并允许跳过指定层。它不等于 KIVI 的 2-bit 布局。文档会随版本变化，配置应按部署 release、模型和 attention backend 核对。  
   来源：[vLLM Quantized KV Cache 文档](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)

4. **普通 prefix cache 命中的是相同的连续前缀。** vLLM 当前文档提供前缀匹配粒度等配置，但可命中的边界与 cache group、模型状态布局和实际版本有关；公开配置名称不能代替目标运行时的复用验证。  
   来源：[vLLM Engine Arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)、[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

5. **非前缀复用仍是另一类系统问题。** Tessera 研究在不同 prompt 位置重复出现的检索内容单元如何复用 KV，并协调本地、远端与缺失状态。论文中的收益绑定其模型、RAG/Agent trace 和集群设置，不能视作普通 prefix cache 的现成功能。  
   来源：[Tessera 原论文 v1](https://arxiv.org/abs/2609.32999v1)

6. **可复用 cache 容量取决于访问 trace 和淘汰策略。** KVSET 将 LRU 前缀访问 trace 用于估算不同容量下的工作集覆盖；其 TiB 级容量结论来自论文内部 coding-agent trace、runtime 和 cache 配置，不能直接搬成其他服务的容量规划值。  
   来源：[KVSET 原论文 v1](https://arxiv.org/abs/2609.27746v1)

## 未验证边界

- KV Cache 公式只估算特定 attention layout 下的数值载荷；block rounding、scale、workspace、通信、运行时和 GPU allocator 会改变实际分配。
- 第 3.13 节代码和预期输出仅作静态审阅及手算，没有执行；没有在目标 GPU 上测量 cache bytes、质量、延迟或吞吐。
- vLLM 与 TensorRT-LLM 在线文档是版本化或动态接口说明；生产部署须锁定实际 release、模型、backend 和配置。
- Tessera 与 KVSET 是具体研究系统及 trace 的证据，不构成通用容量或性能建议。
