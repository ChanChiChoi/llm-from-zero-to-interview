# 第二十三册 AI Infra 基础设施边界与教学组织证据

## 研究问题与范围

- 研究日期：2026-12-01。
- 问题：AI Infra 入门章应呈现哪些稳定系统边界；如何避免把某一编排器、监控工具或模型平台误写成基础设施全貌；训练与在线推理的资源路径怎样连接到全书结构。
- 范围：GPU/NPU 集群、网络与存储、作业/设备调度、训练和推理平台、实验与模型产物、观测与运维治理。此记录服务于第23册定位及第1章，不替代各专题章的事实核验。
- 检索入口：AI infrastructure course, ML systems textbook, Kubernetes GPU scheduling, Slurm GRES, DCGM monitoring diagnostics, OpenTelemetry signals, MLflow Tracking；并查看相应课程/文档原文。

## 主要发现与边界

1. **AI Infra 是软硬件和工作负载共同构成的系统问题。** [AI Infrastructure · MLSys Fall 2026](https://mlsys.github.io/) 将 GPU/NPU、内存层级、通信、加速器编程、编译器与运行时、分布式训练和推理放在同一课程范围，并强调量化测量、可复现性和迭代优化。该课程可作为当前课程组织的样本，不能证明某一种章节编排普遍最有效。
2. **设备暴露、作业调度和集群平台是不同接口层。** [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) 要求节点配置厂商驱动与 device plugin，再由集群声明/调度扩展资源；[Kubernetes device plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) 说明插件把设备清单注册给 kubelet 并使资源可供 API Server 调度。HPC 一侧的 [Slurm GRES scheduling](https://slurm.schedmd.com/gres.html) 则展示作业如何声明和分配 GPU 等通用资源。两者支持“AI Infra 不等于单一调度器”的具体例子，不支持对所有组织的产品选型作结论。
3. **GPU 运维包含观察、健康判断和主动诊断，三者不可混为一谈。** [NVIDIA DCGM overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/) 覆盖 GPU 遥测、健康、策略、配置、诊断、作业统计和 NVSwitch；[health monitoring](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html) 是基于遥测的被动监测，[diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html) 会施加测试负载并消耗资源。正文不能将诊断描述成无扰动的常驻监控，也不能把某厂商工具当作通用定义。
4. **遥测信号的标准边界需要按当前规范写。** [OpenTelemetry signals](https://opentelemetry.io/docs/concepts/signals/) 当前列出 traces、metrics、logs、baggage；events 被描述为特定类型的 log，profiles 仍处于开发或提案阶段。旧稿把 events 与 profiles 并列写成已经稳定的通用观测信号，需改为按实际数据类型和成熟状态说明。
5. **实验追踪只是一类平台能力的例子。** [MLflow Tracking](https://mlflow.org/docs/latest/tracking/) 记录 run、参数、代码版本、指标及产物；这可以支持实验血缘示例，不能把 AI Infra 缩减为 MLflow 或据此定义所有评估平台。
6. **教学组织可从工作负载路径和系统协同出发。** [MLSysBook](https://mlsysbook.ai/) 提供 ML systems 从硬件、系统软件到训练/推理的整体覆盖样本；课程材料强调系统测量和复现。对本册读者更合适的入口，是追踪一次训练作业和一次推理请求如何消耗资源、被平台调度、观测和恢复，而不是先背工具名单。此为基于课程与书型样本的编辑推断，不是已验证的学习效果结论。

## 可支持的正文判断

- AI Infra 涵盖硬件、互联、存储、资源调度、训练/推理运行时与平台、数据/模型产物、可观测性及治理；不同组织会合并或拆分这些能力。
- 训练工作负载常需要协调多设备、通信和持久化状态；在线生成服务还需处理请求队列、延迟、并发和 token 级输出。两者的资源路径不同，但共用底层硬件、网络、存储和运维能力。
- 工具只能作为职责边界的例子。章节应讲清问题、对象和责任接口，不据单个产品推导行业统一架构。

## 未验证或不可外推

- 未开展企业访谈或跨公司架构调查；不声称团队边界、工具选型或能力成熟度存在统一标准。
- 课程大纲和教材只能说明公开材料如何组织主题，不证明本书读者的前置、困难或效果。
- GPU 供应商、驱动、设备插件、作业调度和平台 API 随版本变化；专题正文需注明所引用文档版本与具体场景。
- 本轮未对第23册全部 63 章逐章完成主题与证据审查；本记录仅支撑册级定位与第1章首轮修订。

## 来源索引

| 来源 | 作者/机构与版本 | 阅读位置 | 用途与边界 |
| --- | --- | --- | --- |
| [AI Infrastructure](https://mlsys.github.io/) | MLSys 课程组；Fall 2026 课程页面 | Course overview / coverage | 组织样本：硬件、通信、运行时、训练与推理；不证明普遍教学效果 |
| [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) | Kubernetes 项目；在线文档，访问于 2026-12-01 | GPU scheduling | 厂商 driver/device plugin 是 GPU 资源暴露的前提之一；版本/集群配置依赖 |
| [Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) | Kubernetes 项目；在线文档，访问于 2026-12-01 | Device plugin registration and resources | 插件与 kubelet/API Server 的资源接口；不等于集群完整调度策略 |
| [GRES Scheduling](https://slurm.schedmd.com/gres.html) | SchedMD；Slurm 在线手册，访问于 2026-12-01 | Generic resource scheduling | HPC 作业 GPU 等资源声明/分配实例；依赖 Slurm 版本和配置 |
| [DCGM User Guide](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/) | NVIDIA；latest 文档，访问于 2026-12-01 | Overview / focus areas | GPU 监控、健康、诊断、作业统计等工具能力；厂商范围 |
| [DCGM Health Monitoring](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html) | NVIDIA；latest 文档，访问于 2026-12-01 | Passive monitoring and active checks | 被动健康采样与主动诊断的边界 |
| [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html) | NVIDIA；latest 文档，访问于 2026-12-01 | Goals / beyond scope | 主动诊断会施加测试负载且不能单独判定所有硬件故障 |
| [Signals](https://opentelemetry.io/docs/concepts/signals/) | OpenTelemetry 项目；在线规范概念页，访问于 2026-12-01 | Supported signal list and definitions | 遥测信号术语及成熟状态；以当前规范为准 |
| [MLflow Tracking](https://mlflow.org/docs/latest/tracking/) | MLflow 项目；latest 文档，访问于 2026-12-01 | Overview / concepts | 实验 run、参数、代码版本、指标与 artifacts 的工具实例 |
| [Machine Learning Systems](https://mlsysbook.ai/) | MLSysBook 项目；在线教材，访问于 2026-12-01 | Contents / system coverage | 系统级主题覆盖组织样本；不证明本书读者效果 |

## 2026-12-08 第 1 章来源复核

本次复核通过官方/项目页面再次确认第 1 章保留的事实表述：

- [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) 页面当前文档导航包含 v1.37；GPU 资源调度仍需结合节点上的厂商驱动与 device plugin 配置理解。正文只用它说明资源暴露与调度接口，不把当前文档版本当作永久事实。
- [Slurm GRES](https://slurm.schedmd.com/gres.html) 说明 GPU 等 Generic Resources 需显式配置，作业提交时声明请求；正文将它作为 HPC 作业资源接口实例。
- [NVIDIA DCGM Health Monitoring](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html) 将被动监测定义为读取运行遥测而不运行专门负载；[DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html) 明确诊断可能消耗计算、内存、PCIe、NVLink、CPU、功率与冷却资源，并可能干扰运行中的任务。
- [OpenTelemetry Signals](https://opentelemetry.io/docs/concepts/signals/) 页面仍列 traces、metrics、logs、baggage 为当前支持项；Events（日志的一种）和 Profiles 仍标为开发中或 proposal 阶段。
- [AI Infrastructure · MLSys Fall 2026](https://mlsys.github.io/) 当前课程页将硬件、内存、通信、运行时、分布式训练/推理及可复现测量放在同一系统课程范围；只作为课程组织样本，不据此断言读者效果。

本次没有修改这些事实性段落；MLflow Tracking 的功能描述仍由原记录中 2026-12-01 已核对的官方文档支持。
