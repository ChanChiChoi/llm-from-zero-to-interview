# 第60章 AI Infra 未来趋势：Serverless GPU、异构算力、边缘推理和自治运维

本章承接第52—59章的平台设计与运维主线，讨论工作负载、硬件和运行环境变化后，AI Infra 的资源组织、状态管理与运营方式可能怎样调整。它不把趋势名词当作结论，而要求读者从真实工作负载出发，辨认工程压力、机制、成熟度、前置条件、成本和可验证证据。第61—63章再分别深入前沿模型容量、KV/状态资源和推理/Agent 单位成本。

## 60.0 本章范围与趋势判断方式

说明趋势分析的读者结果与证据边界：区分稳定机制、已有实现、特定系统的测量结果和尚待验证的行业预测。讨论 Serverless GPU、异构加速器、prefill/decode 分离、边缘—云协同、训练评估反馈闭环、Agent 运行基础设施、自治运维、单位任务成本、安全与互操作性；具体产品功能必须注明来源版本，不把单一产品或论文的结果外推成普遍结论。

## 60.1 从趋势名词回到工程压力

围绕“什么工作负载遇到什么瓶颈、方案改变了哪条资源或状态路径、引入了什么新成本、用什么证据验证”建立判断框架。区分促成趋势的机制、采用它的条件、反例和成熟度；提醒读者把公开实现、论文实验、厂商主张和自己的生产观察分别标注，不能用技术热度或路线图替代证据。

## 60.2 Serverless GPU：弹性收益与启动成本

解释 Serverless GPU 将资源申请、部署、扩缩和空闲回收封装成更按需的服务体验，但底层 GPU 与模型状态仍由平台承担。涵盖从请求排队、调度、镜像/权重准备、GPU 内存加载到 runtime ready 的启动路径，分析 scale-to-zero 对长尾模型、突发流量和稳定高频模型的不同影响。以 KServe 当前文档为版本化例子：其 Knative 模式支持 scale-to-zero，而 Standard 模式的 HTTP 请求目前不支持从零扩起；由此说明“自动扩缩”不等同于“零副本冷启动”。评估须同时看冷启动阶段、首请求延迟、排队、模型缓存、warm pool 空闲成本和故障时可恢复性，不给出脱离模型与负载的统一阈值。

## 60.3 异构算力：资源抽象不等于软件兼容

说明 CPU、GPU、NPU、TPU 及边缘芯片的差异不止是设备名称，还涉及显存/内存、互联、驱动、精度、算子、runtime、编译链和可观测性。介绍 Kubernetes Dynamic Resource Allocation 的设备声明、claim、device class 与放置能力，并注明核心 DRA 自 Kubernetes v1.35 起为 Stable；DRA 的独立扩展功能仍可能处于 Alpha/Beta。区分“调度器能匹配设备”与“模型能在该设备上正确、稳定并达到服务目标运行”。以模型—精度—runtime—驱动—设备的兼容矩阵和同任务质量/性能/成本测量支撑选型；将硬件抽象视为可声明能力与适配接口，而不是消除生态差异的万能层。

## 60.4 Prefill/Decode 分离：让模型状态成为可调度资源

从请求过程解释 prefill 处理输入并产生 KV 状态，decode 逐 token 读取并扩展该状态。说明分离到不同 worker 池可以分别配置计算与显存资源、减少两类阶段的相互干扰，但必须安排 KV 状态传递、网络带宽、路由、资源池比例和故障恢复。用 DistServe 论文及 NVIDIA Dynamo v1.6.2 文档作为不同类型的证据：论文结果来自其工作负载、系统与测量条件；Dynamo 文档指出低并发下聚合部署可避免传输和资源池碎片成本，分离部署的收益依赖运行点。读者应沿 TTFT、TPOT、goodput、KV 传输、GPU 分配和网络拓扑做对照实验；本节只建立趋势背景，KV/状态容量和调度由第28—29、62章继续展开。

## 60.5 边缘推理与云边协同

比较端侧/边缘与云端在时延、断网可用性、隐私边界、资源成本、模型能力和更新控制上的差别。说明边缘部署不仅是把模型文件放到设备，还要验证目标芯片后端、算子支持、内存、功耗/热约束、版本更新、失败诊断和设备生命周期；ExecuTorch 的多平台与多 backend 文档可作为当前生态多样性的例子。云边分工应由数据敏感程度、任务复杂度、离线需求和可接受延迟决定。若设置云端回退，必须同时说明哪些输入会离开设备、授权如何传播、何时不回退，以及端侧失败和模型版本不一致如何被发现；不能默认边缘总是更便宜、更隐私或更快。

## 60.6 训练、评估、发布和在线反馈闭环

说明平台为何需要让模型/数据版本、离线评估、发布、在线运行信号和后续改进相互关联。讲清 trace 或线上样本只是候选证据，不会自动成为合格训练数据：还要检查授权、隐私、代表性、标注与过滤、数据版本、评估集污染和回归风险。闭环是可追溯的生命周期联系，不意味着平台应无审查地把生产流量用于训练；模型质量、服务健康和业务效果也不能互相替代。

## 60.7 Agent 基础设施：工具、状态和审计

围绕多步运行期间的任务状态、工具目录与输入输出合同、调用者身份、权限、预算、超时、重试、人工确认、副作用幂等性和可回放 trace 说明 Agent 负载给基础设施增加的状态与治理责任。指出 Agent trace 和 GenAI 语义约定正在发展：OpenTelemetry 的 GenAI 约定当前标为 Development，覆盖模型、工具、检索和 Agent 等信号；记录 prompt、输出和工具参数可能携带敏感内容，应遵守显式采集配置、最小留存和访问授权。Agent Infra 是一组职责，不是一个已经统一定型的产品类别；单位任务成本由第63章展开。

## 60.8 自治运维：自动化能力与风险边界

把自治运维拆成信号收集、异常发现、原因假设、动作建议、受控执行、效果确认和回滚审计。连接 GPU/节点健康、作业状态、模型发布、请求延迟与资源容量等 AI Infra 信号，但不把相关性当成根因。借用 SRE 的 toil 概念解释重复、可自动化运维工作的价值；自动化优先消除可重复的低风险操作。区分只读建议、可逆且限范围的自动动作、影响数据/模型/集群的高风险动作；动作应有身份、授权、预演或 canary、上限、停止条件、结果验证和审计。AI 生成的诊断或修复建议仍需通过运行手册、证据和权限控制，不把“自治”写成无人监督的普遍现状。

## 60.9 成本、能耗与单位有效任务

说明 GPU 小时、输入/输出 token、请求量只是成本观察的不同分母，必须结合完成质量、延迟、失败重试和资源闲置选择口径。对 Agent 或长推理任务，分母可以是完成且通过验收的任务；账目还可能包含工具调用、检索、数据传输、模型缓存、人工复核和失败尝试。讨论能耗比较的边界与测量范围，避免把芯片功耗、机房电力和单位任务能耗混为一谈。将成本和能耗视为设计约束，与质量、安全和服务目标一起比较；成本归因和预算治理的完整方法由第48、63章承接。

## 60.10 安全、合规与互操作性成为平台默认责任

从异构设备、边缘节点、共享缓存、跨运行时适配和 Agent 工具副作用推导身份、数据驻留、密钥、模型/数据来源、供应链、审计与更新控制的重要性，并链接第50—51章的纵深治理。互操作性优先规范可稳定交换的身份、版本、能力声明、模型/数据引用、trace 和部署合同；适配层仍须保留 runtime 与硬件特有能力。统一字段或 API 能降低接入成本，但不能保证数值行为、性能、安全边界或功能完全等价。

## 60.11 用工程证据回答趋势题

面试或方案评审时，先说明负载和用户目标，再指出当前瓶颈；随后解释候选趋势改变的机制、必须满足的条件、新增成本与失败路径，最后给出分阶段验证方式和回退选择。以“长尾模型流量是否适合 scale-to-zero”作为练习：先看流量曲线与冷启动分布，再把模型准备时间、首请求目标、warm pool 资源和存储缓存一起测量；比较常驻副本、部分预热和按需启动，说明不同结果会怎样改变选择。练习是推理框架，不提供虚构的生产数字或统一准入门槛。

## 60.12 与第61—63章的衔接与本章小结

收束趋势判断方法：从工作负载、状态、资源路径和运行证据推导方案，不以趋势名词代替设计。说明后续第61章深入前沿模型容量规划，第62章分析 KV/混合架构状态的资源模型，第63章讨论推理与 Agent 的单位成功任务成本；读者可以据此将趋势判断转成容量、状态和成本问题。

## 研究来源与边界

- KServe 0.21 控制面与安装文档用于核对 Knative 和 Standard 部署模式、自动扩缩与 scale-to-zero 的差异：<https://kserve.github.io/website/docs/concepts/architecture/control-plane>、<https://kserve.github.io/website/docs/admin-guide/kubernetes-deployment>。
- Kubernetes Dynamic Resource Allocation 文档用于核对核心功能的 Stable 状态、设备 class/claim/调度职责；DRA 的可选 API 与功能另有 Alpha/Beta 生命周期：<https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/>、<https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/dra-features/>。
- DistServe OSDI 2024 论文用于核对 prefill/decode 分离所针对的阶段干扰与资源规划问题：<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>。论文测量结论仅适用于其工作负载、模型、拓扑、SLO 与测试环境。
- NVIDIA Dynamo v1.6.2 文档用于核对一个具体分离式 serving 实现的 KV 状态传输、并发和资源池取舍：<https://docs.nvidia.com/dynamo/v1.6.2/knowledge-base/concepts/system-architecture/disaggregated-serving>。它是特定实现文档，不代表所有推理 runtime 的行为。
- PyTorch ExecuTorch 1.5 边缘平台文档用于核对其支持的平台与多 backend 现状：<https://docs.pytorch.org/executorch/stable/edge-platforms-section.html>。它不证明任何具体模型在每款设备上的性能或质量。
- OpenTelemetry GenAI semantic conventions 用于核对当前约定状态、覆盖对象与内容遥测的敏感边界：<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md>、<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md>。该仓库当前标为 Development，字段与版本仍须按目标 instrumentation 检查。
- Google SRE《Eliminating Toil》用于说明可自动化重复运维工作的概念边界：<https://sre.google/sre-book/eliminating-toil/>。它不是 AI 自治运维效果评测。

以上资料在 2026-12-02 检索。文中将机制趋势、公开实现和研究测量分开说明；未对不同平台作未经同条件复现的性能比较，也未预测任何厂商或方案的市场占有率。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-ai-infra-trends-2026-12-02.md)。
