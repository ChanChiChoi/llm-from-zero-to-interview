# 第23册第60章研究记录：AI Infra 趋势与平台边界

- 检索日期：2026-12-02
- 研究范围：Serverless GPU 与 scale-to-zero、异构设备分配、prefill/decode 分离、边缘部署、GenAI/Agent trace、重复运维自动化和成本口径。
- 读者任务：根据工作负载与服务目标判断趋势何时值得试用，识别新引入的资源路径、状态、依赖、成本和安全边界。
- 资料选择：优先查阅官方技术文档和原始系统论文；同时查找实际系统的工程设计说明和面向工程师的机制解释。没有将宣传性 roadmap、社交媒体或单次 benchmark 当作行业结论。

## 主要发现

1. **Serverless 是资源生命周期和请求承载方式的选择，不是消除 GPU 与模型状态。** KServe 0.21 当前控制面文档区分 Standard 与 Knative 模式；scale-to-zero 在 Knative 模式提供，Standard 部署的 HTTP 请求目前不支持从零扩起。该事实属于 KServe 文档描述的具体版本和模式，不能外推为所有 serverless serving 系统的实现。
2. **异构资源分配已经有稳定的通用接口，但资源可分配不等同于模型栈可移植。** Kubernetes DRA 核心自 v1.35 起 Stable，通过 device class/claim 等机制匹配设备；当前文档仍列出独立 Alpha/Beta 功能。模型算子、精度、runtime、驱动与性能表现仍需按设备组合核验。
3. **Prefill/decode 分离能分别规划阶段资源，且会把 KV 状态传输放到关键路径。** DistServe（OSDI 2024）针对 TTFT/TPOT 目标分别配置资源，并将阶段放置与集群带宽联系起来。NVIDIA Dynamo v1.6.2 对自身系统说明，低并发下聚合 worker 可避免传输与池化碎片，阶段争用时分离可能有益；该文档描述的是特定实现，不能推断为所有工作负载的最佳方案。
4. **边缘部署生态多平台、多 backend。** ExecuTorch 1.5 文档覆盖移动、桌面、嵌入式与多种加速 backend。文档不证明任一具体模型在每种设备上的质量、性能或能耗，目标设备必须实测。
5. **GenAI 与 Agent 遥测仍在形成约定。** OpenTelemetry 的 GenAI 语义约定独立仓库当前标为 Development，覆盖模型调用、工具执行、检索和 Agent 等数据；输入、输出、指令与工具定义可能包含敏感内容，内容捕获须显式配置。
6. **自治运维的稳健起点是识别并减少可重复、可自动化的 toil。** Google SRE 的 toil 定义不支持“模型已能普遍自动修复生产故障”这一推断。将自动建议与高影响执行分层，并要求证据、授权、回滚和审计，是工程风险控制决定，不是某个 AI 运维产品效果的主张。
7. **单位任务成本依赖分母和系统边界。** GPU 时间、token、请求和成功任务分别回答不同问题；比较时要包含任务质量、失败重试、工具/检索开销与人工复核等相关成本。此处为计量口径分析，不提供通用成本数值或节能率。

## 来源及支持边界

### 官方平台与标准文档

- KServe 0.21, Control Plane：<https://kserve.github.io/website/docs/concepts/architecture/control-plane>
  - 支持：控制面部署模式、Knative scale-to-zero、缓存控制器和模式差异。
  - 边界：不能证明特定模型冷启动时间、成本优势或任何集群的 SLO。
- KServe 0.21, Kubernetes Deployment Installation：<https://kserve.github.io/website/docs/admin-guide/kubernetes-deployment>
  - 支持：Standard 模式采用的 Kubernetes 资源，以及其 HTTP scale-from-zero 当前不支持的说明。
  - 边界：产品文档状态会变更；下游实施应检查目标版本。
- Kubernetes, Dynamic Resource Allocation：<https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/>
  - 支持：DRA 核心功能自 Kubernetes v1.35 起 Stable，设备类别和资源声明的基本行为。
  - 边界：没有证明具体厂商驱动、模型运行时或设备组合的完整兼容性。
- Kubernetes, DRA Features：<https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/dra-features/>
  - 支持：可选 DRA 功能按 Alpha/Beta 单独管理的事实。
  - 边界：不可将单项 Alpha/Beta 状态归纳为整个 DRA 核心不稳定。
- PyTorch ExecuTorch 1.5, Edge：<https://docs.pytorch.org/executorch/stable/edge-platforms-section.html>
  - 支持：公开列出的平台类别和 backend 范围。
  - 边界：不支持未列模型/设备上的质量和性能结论。
- OpenTelemetry GenAI Semantic Conventions, README：<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md>
  - 支持：约定仓库当前标为 Development 及覆盖信号类别。
  - 边界：main 分支会变化；记录为 2026-12-02 检索时状态，使用时核对 revision/schema。
- OpenTelemetry GenAI Spans：<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md>
  - 支持：生成内容可能敏感，且可显式配置内容采集；当前文档指定默认不捕获内容。
  - 边界：真实 instrumentation 行为需按具体实现和版本检查。
- Google SRE, “Eliminating Toil”：<https://sre.google/sre-book/eliminating-toil/>
  - 支持：SRE 对 toil 的定义及减少重复手工运维工作的目的。
  - 边界：不是 AI 故障诊断或自治修复的实证评测。

### 论文与工程实现资料

- Zhong et al., “DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving,” OSDI 2024：<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>
  - 支持：论文提出的 prefill/decode 分离机制、TTFT/TPOT 目标和阶段资源/拓扑规划思路。
  - 边界：报告结果对应论文指定模型、流量、硬件、拓扑和 SLO，不作为跨平台保证。
- NVIDIA Dynamo v1.6.2, “Disaggregated Serving”：<https://docs.nvidia.com/dynamo/v1.6.2/knowledge-base/concepts/system-architecture/disaggregated-serving>
  - 支持：该系统对 KV 传输、pooling 和不同并发点的工程说明。
  - 边界：供应商文档介绍其产品实现，不代表其它 runtime 同样具备这些行为或表现。
- Modular, “Prefill-Decode Disaggregation” engineering handbook：<https://github.com/modular/llm-inference-handbook/blob/main/docs/inference-optimization/prefill-decode-disaggregation.md>
  - 支持：面向工程读者解释阶段拆分、KV 传输与系统收益之间的关系。
  - 边界：作为工程讲解资料使用，不替代系统实测或论文结果；具体建议按其示例版本理解。
- Sake’s ML Performance, “Disaggregated Serving”：<https://sakex.github.io/ml-perf/optimizations/quality_neutral/disagg.html>
  - 支持：整理拆分服务的机制与 KV 传输成本，作为教学/工程背景材料。
  - 边界：非标准或普遍性能证明；实现和集群条件各异。

## 结构判断与适用范围

本章将趋势组织为资源弹性、硬件异构、推理状态、执行位置、生命周期闭环、Agent 状态和运维自动化，再用成本、安全和互操作性横向约束。这样可以把“方向名词”还原为可追踪的资源/数据路径和验证问题。未纳入供应商排名、市场份额、硬件性能表、统一 ROI 阈值或对无人运维的时间预测，因为现有材料不足以支撑跨系统结论。

本记录描述 2026-12-02 可访问的公开证据，不声称穷尽 Serverless GPU、Edge AI 或 AIOps 研究。
