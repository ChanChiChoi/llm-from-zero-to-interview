# Book 12 Chapter 7：部署面试的研究证据

本记录只保存本轮修订使用的外部知识及其适用边界。正文修改范围和验收状态见对应 `progress/` 记录。

## 请求调度、KV 管理与阶段解耦

- **PagedAttention** 将每个请求的 KV 缓存按逻辑块组织，并把逻辑块映射到不必连续的物理块；论文还讨论了跨请求共享及由此带来的显存利用率变化。论文报告的吞吐收益属于其模型、硬件、请求与基线设置，不能直接当作任意服务的提速承诺。[论文页面](https://arxiv.org/abs/2309.06180)
- **vLLM v0.33.0 cache 配置文档**把 block size 定义为每个连续 cache block 的 token 数，并将 FP8 等 cache dtype 的可用性绑定到平台和模型配置。章节据此要求验证目标硬件与模型支持，不从“配置项存在”推导部署兼容。[Cache 配置文档](https://docs.vllm.ai/en/v0.33.0/api/vllm/config/cache/)
- **DistServe** 把 prefill 和 decode 分配到不同 GPU，并联合考虑两阶段的资源与并行策略；论文中的 goodput 结果属于其评测环境和服务目标，不证明任意流量下分池都会更快。[论文页面](https://arxiv.org/abs/2401.09670)
- **vLLM v0.33.0 disaggregated prefilling 文档**将该功能标记为实验性；说明其目标包括分别调节 TTFT 与 ITL、控制尾部 ITL，同时明确写明该功能不提高原始吞吐。章节据此强调网络传 KV、额外队列和池间负载不平衡的成本。[官方文档](https://docs.vllm.ai/en/v0.33.0/features/disagg_prefill/)
- 同一份 vLLM 文档指出，合适的 chunked prefill 也可用于控制尾部 ITL，但块大小需要调优。章节用交错轮次表说明机制，并把它标作调度示意，不把固定轮次当作通用实现。[官方文档](https://docs.vllm.ai/en/v0.33.0/features/disagg_prefill/)

## 推测解码的机制与性能边界

- **Fast Inference from Transformers via Speculative Decoding** 描述了 draft 逐 token 提案、target 并行验证、按 `min(1,p/q)` 接受、首个拒绝处按归一化 `max(p-q,0)` 修正，以及全接受时从 target 的下一位置补一个 token。该构造在采样模式下保持 target 输出分布；论文展示的 2–3 倍结果对应特定 T5-XXL 设置，不能外推为当前引擎或任意任务的加速比。[arXiv 论文页面](https://arxiv.org/abs/2211.17192)
- 章节中的 token/s 估算是构造数字，用来把每轮提交数和两阶段耗时联系起来。真实吞吐还要测 batch 形状、额外 KV、调度、网络、请求长度与输出分布；接受率不是模型固定常数。

## 使用范围

- 官方引擎文档支持其标注版本里的 API 和实现语义；论文支持算法设计和限定条件下的测量。两者都不能替代目标 checkpoint、GPU、请求分布和服务协议下的 profiling、任务评估与安全回归。
- 本轮新增的容量、成本、延迟、采样概率和请求轨迹数字均为显式教学输入，不代表生产配置、实测基线或效果承诺。
