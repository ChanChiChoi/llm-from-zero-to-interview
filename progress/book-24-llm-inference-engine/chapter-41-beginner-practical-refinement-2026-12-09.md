# Book24 第 41 章精修记录（2026-12-09）

## 目标与范围

按本次精修核心，面向初学者以请求路径解释多节点 serving 的通信、延迟和架构取舍，达到能在资深项目工程师面试中讨论排查和部署决策的实战程度。直接替换原章节正文，保留大纲的 31 个章节锚点和研究记录段。

## 改动

- 将 DP 请求分流、TP collective、PP activation、PD KV transfer 和 remote KV fetch 拆成独立路径，说明各自发生的阶段与指标。
- 修正 DP 并非对所有模型都完全独立的表述，补充 MoE/EP 等混合并行例外。
- 将节点内 TP、节点间 PP 写为常见起始拓扑并明确需按链路、模型和 SLO 实测。
- 将带宽下限例子标注为假设；增加排队、目标侧恢复、KV locality、router、admission/backpressure、streaming 和故障处理。
- 将网络定位写成请求级分阶段步骤，补充 NCCL 和服务指标来源。

## 研究与验证

- 新建研究记录：research/book-24-llm-inference-engine/book24-cross-node-serving-network-evidence-2026-12-09.md。
- 参考 vLLM parallelism/DP/metrics 文档、NCCL 2.32.3 文档、DistServe OSDI 2024、Mooncake 与 SGLang PD 文档；版本、证据边界和未验证项见研究记录。
- 仅进行静态 Markdown 检查：锚点、代码围栏、链接与 diff 格式。未运行 NCCL/RDMA/GPU 测试或 benchmark。
