# Book23 第61章 Frontier Model Capacity Planning：研究记录

检索日期：2026-12-02

本记录保存本章写作所需的新知识点、来源与适用边界；不表示生产系统测量结果。

## 核心知识点

### 容量要同时满足内存与服务目标

容量不是模型参数量、最大上下文或孤立 tokens/s 的同义词。模型/硬件/runtime 配置、请求长度与到达分布、显存驻留以及 TTFT、TPOT/ITL 等服务目标共同限定可接纳工作负载。DistServe 的研究把 TTFT、TPOT 与 goodput 放进 prefill/decode 资源规划问题，但其定量结果只适用于论文的模型、实验与拓扑。

### 显式 KV 公式的适用范围

对常规逐层保存 K/V 的注意力层，KV 字节数由两份 K/V 张量、KV head 数、head dimension、缓存元素字节数及各层保留 token 数决定。滑动窗口/分块注意力可能使特定层的缓存长度封顶；动态/静态分配、卸载、量化与前缀共享改变运行时内存或访问代价。该估算不能直接代表 MLA、SSM/Mamba 或含多种状态布局的混合模型。

### Runtime 的设备显存预算依版本和后端

vLLM 稳定版优化文档说明其支持路径会在 warmup 与图捕获后测量剩余内存以确定 KV cache，并说明晚于测量创建的共置进程、缓冲或连接器分配可能占用额外资源。KV 空间不足时，vLLM 可抢占并重算请求；该机制使系统继续运行，但可能损害端到端延迟。chunked prefill 的批次预算影响 ITL、TTFT 与吞吐，文档给出的配置建议不是所有设备和工作负载的统一门槛。

### 服务容量需以混合工作负载和尾部目标验证

输入长、输出短与输入短、输出长造成不同的阶段压力。到达波形、并发状态驻留与长请求调度会改变队列延迟；按 bucket 记录长度、到达率、取消、工具比例，并以目标 SLO 做混合压测，比单点吞吐数字更接近服务结论。capacity planning 教学文章和 Red Hat 分布式推理文章用于组织概念，不把其中示例数值挪作事实。

### MoE 权重驻留不等于活跃计算

每 token 被路由的专家影响计算路径，但未激活专家权重仍可能驻留或被加载/移动。专家放置、路由热点和跨设备通信需要另外测量；active parameter 不能代替总权重驻留估算。

## 来源、版本与证据等级

1. **vLLM：Optimization and Tuning（stable 文档，检索日 2026-12-02）**  
   <https://docs.vllm.ai/en/stable/configuration/optimization/>  
   证据类型：当前实现文档。支持本章关于 warmup/图捕获后的 KV 显存测量、抢占重算、chunked prefill、TP/PP/EP 取舍和监控的描述。其行为依 vLLM 版本、设备后端、模型架构与配置而异。

2. **Hugging Face Transformers v5.15.0：KV cache strategies**  
   <https://huggingface.co/docs/transformers/v5.15.0/kv_cache>  
   证据类型：版本化实现文档。说明 sliding-window/chunked attention 层的缓存上界与 cache offloading；offloading 通过搬运状态节省 GPU 内存，可能损失吞吐。不能代替其他 runtime 的行为说明。

3. **DistServe，OSDI 2024**  
   <https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>  
   证据类型：同行评审系统论文。用于解释 prefill/decode 阶段特征、干扰和按 TTFT/TPOT 分配资源的问题；论文报告的性能提升不可外推为任意服务的保证。

4. **Red Hat Developer：Deploying distributed AI inference: Blueprints & troubleshooting，2026-06-26**  
   <https://developers.redhat.com/articles/2026/06/26/deploying-distributed-ai-inference-blueprints-troubleshooting>  
   证据类型：工程教学文章。用于组织从 TTFT/TPOT 回归诊断、单实例到分布式部署的学习路径；文中方案描述不能代替目标环境测试。

5. **Capacity planning for on-premise LLM inference: how to size GPUs from an SLO，lo0 Tech Blog，2026（页面标示发布约 6 个月）**  
   <https://blog.lo0.es/en/posts/capacity-planning-on-premise-llm-inference/>  
   证据类型：教学/工程文章。用于“模型、硬件、请求画像与 SLO 联立”的教学组织。页面中的具体 70B/H100 示例和推荐区间没有被当成本章事实或通用参数。

## 未验证边界

- 没有对任一真实 frontier 模型做权重或 KV 显存实测。
- 没有从公式推导任意设备数量、并发请求上限、SLO 或服务价格。
- vLLM 与 Transformers 文档的功能说明分别适用于其文档版本及支持后端。
- 具体容量结论须在目标模型 revision、tokenizer、硬件、runtime、精度/量化、请求 trace 与服务 SLO 下通过混合负载和故障演练验证。
