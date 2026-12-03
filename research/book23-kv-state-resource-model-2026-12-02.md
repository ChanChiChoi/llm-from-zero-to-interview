# Book23 第62章 KV/State Resource Model：研究记录

检索日期：2026-12-02

本记录仅整理与请求状态资源模型有关的知识、来源和边界。

## 研究发现

### 页面分配同时影响有效状态和物理占用

PagedAttention 将请求 KV 放入固定 token 容量的 block，允许逻辑相邻的位置映射到不连续物理页，并可按需追加和回收。block 对齐会留下尾页空槽；共享前缀可减少重复页，但页表、分组布局与共享引用也参与真实分配。论文中的性能和“near-zero waste”描述是其特定设计与实验结论，不是所有 runtime 的统一保障。

### 活跃状态和可复用前缀的生命周期不同

vLLM V1 Prefix Caching 文档描述 block pool、请求引用计数、空闲队列、已缓存 block 的逐出以及请求完成时的释放。已被活动请求使用的块和无人引用但仍被索引供未来命中的缓存不能按同一规则回收。某些实现可能将无引用缓存块放在可分配队列中；这说明“被缓存”和“当前有活动 owner”需要单独表示。缓存查找粒度也不能一概而论：stable 文档提供 prefix-match-unit 配置，部分混合 Mamba 配置可在 block junction 保存额外 checkpoint。

### 混合模型需要按 cache group 描述状态

vLLM 当前 Hybrid KV Cache Manager 将 full attention 与滑动窗口或 Mamba 等类别分组管理，并限定具体 coordinator 可支持的组合；滑动窗口外的 block 可释放，prefix reuse 与窗口/检查点边界相关。Automatic Prefix Caching 文档说明某些混合 Mamba prefix checkpoint 只存在于 block boundary，额外共享检查点需特定配置。以上均是版本化实现行为，不能当成模型或引擎的普遍规则。

### 递归状态与 latent cache 不等于标准 K/V 张量

Mamba 论文使用递归状态空间计算来解释其推理机制；DeepSeek-V2 论文介绍 MLA 将 KV 内容压入 latent 表示。其存储形状、更新、保存检查点和复用方式不同，标准显式 KV 公式不能直接代用。目标模型和 runtime 的 state schema 才能给出具体字节预算。

### 前缀缓存共享有多租户边界

NDSS 2025 研究展示了通过缓存共享信号推断其它租户 prompt 的侧信道。vLLM 当前 Security 文档明确说明，同一 server process 中的请求共享缓存和调度，不构成租户隔离；可选择 cache_salt 限制前缀匹配域，但 salt 是特定风险缓解，不替代进程/部署隔离。共享范围应由可信网关控制，盐值也不应由不可信调用方自由指定。

### Offloading 与静态缓存改变资源交换方式

Transformers v5.15.0 文档区分动态缓存和静态预分配缓存，后者有利于编译/固定形状但可能为空槽付出内存和计算；其 offloaded cache 会在 CPU 与 GPU 之间搬运 layer state 以节省显存，吞吐可能下降。vLLM 有自己的 KV offloading 接口与 backend 支持范围。此类实现不可互相类推。

## 来源与版本

1. **PagedAttention，SOSP 2023**  
   <https://arxiv.org/abs/2309.06180>  
   原始系统论文，支持 block-based KV、非连续物理页、动态增长与论文测量范围。

2. **vLLM V1 Prefix Caching 设计文档（stable）**  
   <https://docs.vllm.ai/en/stable/design/prefix_caching/>  
   当前实现路径：block pool、请求 block 列表、引用、分配、完成释放和 LRU 淘汰。页面显示文档更新时间 2026-06-23；运行时实现后续仍可能改变。

3. **vLLM Hybrid KV Cache Manager 与 Automatic Prefix Caching（stable）**  
   <https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/>  
   <https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/>  
   检索于 2026-12-02。支撑当前文档所述 attention groups、sliding-window block 处理、Mamba block-grid 状态与某些共享检查点限制。

4. **vLLM KV Offloading Usage Guide（stable）与 Transformers v5.15.0 Cache strategies**  
   <https://docs.vllm.ai/en/stable/features/kv_offloading_usage/>  
   <https://huggingface.co/docs/transformers/v5.15.0/kv_cache>  
   版本化 runtime 文档，说明两类系统各自的缓存 offload 路径与限制，以及 Transformers 的 dynamic/static cache 选择。offload 能降低特定设备的缓存占用，但引入搬运成本；不能假设对所有 workload 都提高吞吐。

5. **SGLang: Efficient Execution of Structured Language Model Programs，NeurIPS 2024**  
   <https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf>  
   支撑 RadixAttention 的前缀树式 KV cache reuse 设计；论文结果只代表其论文环境。

6. **Mamba: Linear-Time Sequence Modeling with Selective State Spaces**  
   <https://arxiv.org/abs/2312.00752>  
   模型机制论文，用于说明 selective SSM 的 recurrent inference 视角。论文不规定 serving runtime 的 state allocator。

7. **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model**  
   <https://arxiv.org/abs/2405.04434>  
   机制来源，介绍 MLA 使用压缩 latent 表示 KV。论文报告的压缩比不作为本文通用容量参数。

8. **vLLM Security（stable，footer 2026-11-30）**  
   <https://docs.vllm.ai/en/stable/usage/security/>  
   支撑同进程多租户隔离边界、cache_salt 作用/限制和共享成本的 vLLM 版本化说明。

9. **I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving，NDSS 2025**  
   <https://www.ndss-symposium.org/wp-content/uploads/2025-1772-paper.pdf>  
   同行评审安全研究，展示在论文设定下 cache sharing 产生 prompt 推断侧信道的可能性；不表示所有系统配置均可被相同方式利用。

10. **University of Washington CSE 599K: Memory Management in LLM Serving Systems（2025-05-25）**  
   <https://notes.elimelt.com/ml/serving-systems/memory-management>  
   课程教学笔记，用于组织 allocation、paging、sharing 与 eviction 的解释。作者明确标注其部分 prefix-sharing 性能数字缺少完整基准条件；本章不采用其数字和基线。

11. **Hugging Face: Continuous batching from first principles（2025-11）**  
    <https://huggingface.co/blog/continuous_batching>  
    教学文章，用于解释 KV 状态对连续批处理和变长请求管理的作用；不将其性能表达当作无条件结论。

## 未验证边界

- 未对任意真实模型的 KV、latent 或递归 state 做显存 profile。
- 未复现 PagedAttention、RadixAttention 或 cache side-channel 实验。
- vLLM 与 SGLang 文档对应具体实现版本，不能代替其它 runtime 的配置与安全边界。
- migration/restore 是否可用必须查 model/runtime/schema 的明确支持；本章不承诺通用可移植状态格式。
