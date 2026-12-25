# 第二十三册 AI Infra：2026-12-25 联网复核记录

复核日期：2026-12-25。用途：在前序 2026-12-01/02 证据与 2026-12-07/08 逐章精修基础上，复核 2026 年 AI 基础设施硬件/平台发布信息并汇总本轮整理边界。本轮未运行集群/GPU/调度/推理/存储/代码，未逐条打开全部外链。

## 1. NVIDIA Rubin 平台发布（2026-01-05，厂商材料）

- 检索到 NVIDIA 2026-01-05 CES 发布 Rubin 平台博客（https://blogs.nvidia.cn?p=92374/）：称平台由 Vera CPU、Rubin GPU、NVLink 6 交换机、ConnectX-9 SuperNIC、BlueField-4 DPU、Spectrum-6 以太网交换机六类芯片协同构成，包含 Vera Rubin NVL72 机架与 HGX Rubin NVL8；并提及每 GPU 3.6 TB/s NVLink 6、机架 260 TB/s、第三代 Transformer 引擎（硬件加速自适应压缩、NVFP4 推理能力）、机密计算/RAS 引擎、推理上下文记忆存储平台（BlueField-4 支持 KV 缓存共享复用）等。
- 发布方还声称推理 token 成本最多降至 Blackwell 的 1/10、MoE 训练所需 GPU 数量为 1/4、装配维护速度提升等。这些是供应商发布主张/特定设置，不是本册或目标集群的独立实测，不构成普遍性能/成本承诺。
- 写入第 60 章 60.3“异构算力”作为平台代际发布与证据边界说明，提醒 NVLink 域内、跨节点网络与 KV 存储平台分别解决不同资源和状态问题。正文未据此改容量公式/硬件规格/成本结论。

## 2. 既有 2026 证据与版本边界（保留）

- 前序研究记录（research/book-23-ai-infra/book23-ai-infra-foundations-2026-12-01.md、book23-accelerators-2026-12-01.md、book23-ai-infra-cost-governance-2026-12-02.md、book23-ai-infra-trends-2026-12-02.md、book23-*-2026-12-02.md 等）覆盖加速器/带宽、存储/checkpoint、集群容量、训练/推理调度、数据/模型/评估/实验、可观测/故障/成本/安全等来源，正文按各自日期/版本/条件引用。
- AI Infra 硬件/云/引擎/调度/存储/可观测规范与供应商发布更新快，厂商/论文/博客/官方文档/benchmark 各自支持不同主张；本册正文保留硬件型号、vLLM/SGLang/Triton/TGI、Kubernetes/设备插件、OpenTelemetry/GenAI 等版本/字段/日期与未验证项，不把它们写成永久标准。

## 3. 使用边界

- 本轮未运行 MCP/A2A（另册）/K8s/调度器/推理引擎/存储基准/故障演练；未构建 PDF；公式/表格/Mermaid 未做目标平台实际渲染；外链未全量在线打开；Rubin 及其他 2026 发布未独立验证。
- 教学估算、队列/容量/成本算例均为说明结构，不是采购/容量/性能/可靠性承诺；生产决策需以目标硬件、软件版本、负载分布、压测/故障演练和合同为准。
