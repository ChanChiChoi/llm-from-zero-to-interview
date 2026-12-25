# Tensor Parallel、Pipeline Parallel 与分布式 KV cache 研究证据

- 检索日期：2026-12-09。
- 用途：支撑第二十四册第 56 章对 serving 并行组、TP/PP 通信、KV cache 分布、跨池 KV 传输与性能判断的教学说明。
- 边界：公开文档说明的是特定实现及其当前行为；不能据此推断所有模型、kernel、硬件拓扑或 serving 框架都采用同一布局或性能特征。本文未部署多 GPU 集群，也未实测延迟、吞吐、KV 容量或通信成本。

## 来源与可支持的结论

### vLLM Parallelism and Scaling，v0.34.0

- 来源：[Parallelism and Scaling](https://docs.vllm.ai/en/v0.34.0/serving/parallelism_scaling/)，vLLM 文档版本 v0.34.0，2026-12-09 检索。
- 支持：单模型副本可使用 TP 和 PP；文档给出了单机 TP、多节点 TP+PP 的部署方式及 executor 选项。部署选择应先看模型能否装入可用 GPU，再结合节点拓扑配置并实测。
- 不支持：不能把示例配置推广成所有模型和 GPU 拓扑的最优值，也不证明更大的 TP/PP 会自动带来更低延迟或更高吞吐。

### vLLM Context Parallel Deployment，v0.34.0

- 来源：[Context Parallel Deployment](https://docs.vllm.ai/en/v0.34.0/serving/context_parallel_deployment/)，vLLM 文档版本 v0.34.0，2026-12-09 检索。
- 支持：文档描述 KV cache 可沿 KV head 维度随 TP 分片；当 TP ranks 多于可用 KV heads 时会出现 KV cache 重复，DCP 可沿 token 维继续分片，但会增加通信。具体布局受模型和实现影响。
- 不支持：不能将某个 GQA/MLA 模型的 KV layout 说成所有模型的固定规则，也不能将 DCP 的配置示例理解为普遍最优部署。

### NVIDIA NCCL Collective Operations，NCCL 2.32 系列文档

- 来源：[Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，页面标注 NCCL 2.32.3，2026-12-09 检索。
- 支持：AllReduce 将各 rank 的输入执行约定规约并让各 rank 收到结果；Broadcast、Reduce 等也有明确的 rank 参与语义。collective 必须由相关 rank 按兼容的 count 和 datatype 参与，调用不一致可能导致 hang、崩溃或数据损坏。
- 不支持：NCCL 文档不意味着每种 TP 模型层都只使用 AllReduce，也不保证某种 collective 在所有拓扑上具有相同代价。

### Sarathi / Sarathi-Serve

- 来源：[Sarathi 论文页面（Microsoft Research）](https://www.microsoft.com/en-us/research/publication/sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills/)；[Sarathi-Serve，USENIX OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)，2026-12-09 检索。
- 支持：prefill 与 decode 的工作形态差异会让微批工作不均，造成 pipeline 等待空隙；论文研究 chunked prefill 和调度方式如何改变调度与空泡。
- 不支持：论文中的加速数字与实验条件不能直接套到本书示例或任意线上集群。

### vLLM Disaggregated Prefilling，当前 stable 文档

- 来源：[Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)，文档标识为 experimental，2026-12-09 检索。
- 支持：prefill/decode 分离需要 connector/传输机制传递 KV cache，公开实现仍有实验性边界。
- 不支持：不能仅凭分离阶段就推断吞吐提升；本章不把某个 connector、协议或调度行为说成通用实现。

### NVIDIA Dynamo Disaggregated Serving，latest 文档

- 来源：[Disaggregated Serving](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving)，2026-12-09 检索。
- 支持：一条 disaggregated serving 路径可由 prefill worker 生成 KV cache、传递至 decode worker，再由 decode worker 继续生成；具体传输元数据与执行路径可随 backend 不同。
- 不支持：NVIDIA Dynamo 的 NIXL / router 行为不是其他框架的默认行为，也未证明跨节点 KV 传输始终划算。

## 写作时的限制

1. 先从“一个请求进入一个并行 serving group”的运行路径解释，不以公式作为开场。
2. 把 rank、GPU、stage、worker、replica 分开命名；明确路由目标通常是具备完整模型执行能力的 serving group。
3. 将跨 rank KV 分片与跨 worker KV 迁移/复用分开讲。
4. 性能选择写成可执行的对照实验：记录同一模型、提示长度、输出长度、并发、拓扑和 cache 状态，再对比 TTFT、ITL/TPOT、goodput、阶段耗时和显存；不提供未经实测的通用阈值。
5. 对 cache 迁移至少交代模型版本、KV 格式/layout、dtype、block 对齐、层/头映射、请求状态和接收端容量等兼容前提；不兼容时回退重算或失败处理。
