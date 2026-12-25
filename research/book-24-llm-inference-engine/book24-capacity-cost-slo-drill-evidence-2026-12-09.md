# 第二十四册第 59 章：容量、成本、SLO 与故障演练研究记录

## 研究问题与范围

- 日期：2026-12-09。
- 读者任务：面对一个正在上线或扩容的 LLM serving 服务，能够说明要采集哪些负载数据、怎样把 benchmark 变成有 SLO 约束的容量判断、如何核算资源成本、如何设置用户侧 SLI/SLO、以及怎样用故障演练检验恢复能力。
- 研究范围：在线推理的负载与容量、vLLM 公开指标和压测口径、SLO/error budget、过载管理与故障演练。该章不承诺通用 GPU 数量、利用率阈值、供应商价格或模型性能数字。
- 检索：2026-12-09 浏览 vLLM stable 文档及 Google SRE 官方书籍/Workbook 页面；通过页面原文核验具体指标定义和实践建议。

## 研究发现与正文采用方式

1. **QPS 只能描述请求到达频率，无法单独代表推理负载。** 请求输入/输出长度、并发驻留时间、缓存命中、模型和并行配置会改变资源消耗。容量判断应以代表性生产请求分布和目标用户体验为前提，同时记录请求率、输入与输出 token 速率、长度分布、并发、队列、KV cache 与延迟。这里的容量是“在给定负载和 SLO 下可稳定服务的工作量”，不是硬件不变的单一常数。
2. **Prefill 与 decode 的测量不能混成一个 token 数。** 输入 token 主要进入 prompt 处理，输出 token 会让序列继续占用调度和 KV 状态；两类负载的资源画像不同，实际系统还受模型结构、缓存、批处理和执行实现影响。正文使用对照案例说明差异，不把单个比值外推为所有模型。
3. **基准测试要匹配线上请求和到达模式，并报告约束下的成功吞吐。** vLLM 的 `bench serve` 支持输入/输出长度、请求到达率、并发上限、渐进增加请求率，以及按 TTFT、TPOT、E2E latency 设定 goodput 条件。请求率和并发上限作用不同；发送速率不等于系统实际完成速率。容量结论必须记录模型、GPU/拓扑、并行、精度、软件版本、输入输出分布、缓存状态、到达模式和 SLO。
4. **延迟指标名称相似不代表口径相同。** vLLM 文档指出 benchmark 工具之间的术语未标准化；其客户端 ITL 汇总相邻流式输出间隔，TPOT 则按请求计算并聚合，推测解码等情况下两者会明显不同。正文要求面试者追问测量起点/终点、分母、流式分块和聚合方法，不能只比较指标名字。
5. **安全余量必须由波动和故障场景推导。** Google SRE 对负载管理强调多种策略组合，没有一个适用于所有服务的负载均衡配置。正文不保留“按 60%–80% 规划”这类未给条件的通用阈值；要求从实测的 SLO 合格容量出发，再分别检查突发流量、流量倾斜、扩容冷启动、发布期间重叠资源，以及一个 worker/故障域退出后的剩余容量。
6. **容量与 KV cache、排队和并发共同变化。** vLLM 当前指标暴露 running/waiting requests、排队时间、KV cache 使用、preemption、prefill/decode 时长和请求级时延等观测项。它们能帮助定位瓶颈，但不是跨引擎通用 API，也不能只凭 KV 利用率单指标设定容量。正文建议将资源信号与用户侧 SLI 同屏关联，避免把瞬时高占用直接当作故障。
7. **成本模型必须使用组织自己的计费和资源事实。** 本次未研究或引用任何云厂商价格。正文将成本口径定义为实际账单/内部 GPU 资源成本，加上峰值预留、故障冗余、发布重叠、网络/存储及运维成本；成本分母须说明是成功响应、总请求还是分类型 token，并分别展示输入、输出及缓存命中等业务口径。不得沿用旧稿的虚构 GPU 小时单价和月度总价。
8. **SLO 应从用户活动和可测 SLI 开始，SLA 是业务合同。** Google SRE Workbook 建议先明确用户与关键任务，再选择少量易于测量、能代表用户体验的指标；SLO 目标需基于产品取舍。对流式 LLM 服务可组合请求成功/超时、TTFT、输出间隔或请求级 TPOT、端到端完成时间，并按有业务意义的 workload 分组。任何阈值均为团队与用户约定，示例值不能外推为行业标准。
9. **Error budget 与告警是决策工具。** 错误预算的计算口径跟随 SLI/SLO：时间型可用性预算与请求型成功率预算不能混算。Google SRE 介绍基于 burn rate 的 SLO 告警并讨论多窗口设计；正文只讲方法和动作，不把示例 burn rate 当通用阈值。发布策略应由团队明示的 error-budget policy 决定，不必然等于自动冻结所有发布。
10. **过载处理和演练都要有边界。** Google SRE 对过载的处理包含受控降级等选项；Incident Response Workbook 建议通过受控、尽量不影响真实用户的演练练习工具、协作和流程，并在演练后复盘。正文把演练写成有范围、负责人、告警/中止条件、恢复步骤和复盘项的操作，不鼓励无护栏的线上故障注入。

## 来源与证据边界

| 来源 | 版本/日期 | 支持的主张与限制 |
| --- | --- | --- |
| [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/) | stable 文档；2026-12-09 访问 | 支持当前公开的队列、KV cache、请求时延、prefill/decode、token 等指标名称和描述。文档会随 stable 更新；不是所有引擎都实现相同指标，指标存在不能单独证明系统健康或容量充足。 |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/) | stable 文档；2026-12-09 访问 | 支持客户端测量点、TTFT/ITL/TPOT 口径及术语不统一的提醒。只说明 vLLM 公开 benchmark 的定义，不能代表其他工具的定义。 |
| [vLLM `bench serve` CLI](https://docs.vllm.ai/en/stable/cli/bench/serve/) | stable 文档；2026-12-09 访问 | 支持请求率、最大并发、到达模式、渐进请求率和 goodput/SLO 相关功能的说明。CLI 选项会随版本变化；正文不复制依赖版本的完整命令行参数。 |
| [Google SRE Workbook: Implementing SLOs](https://sre.google/workbook/implementing-slos/) | 在线 Workbook；2026-12-09 访问 | 支持从用户活动选择 SLIs、保持指标简单、区分服务目标与合同的实践原则。其示例和建议不构成所有业务的固定阈值。 |
| [Google SRE Workbook: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) | 在线 Workbook；2026-12-09 访问 | 支持用 error-budget burn rate 将 SLO 转为可操作告警的思想；具体窗口和阈值需按本服务预算与响应能力设计。 |
| [Google SRE Workbook: Managing Load](https://sre.google/workbook/managing-load/) | 在线 Workbook；2026-12-09 访问 | 支持负载管理需组合策略、并不存在适用于所有服务的单一配置这一实践判断。内容以大规模服务和负载均衡经验为背景，需迁移时结合 GPU serving 特性。 |
| [Google SRE Book: Handling Overload](https://sre.google/sre-book/handling-overload/) | 在线 SRE Book；2026-12-09 访问 | 支持过载时可通过受控降级减轻计算/系统压力。书中例子并非 LLM serving 配置，正文仅迁移处理思路。 |
| [Google SRE Workbook: Incident Response](https://sre.google/workbook/incident-response/) | 在线 Workbook；2026-12-09 访问 | 支持通过受控情境练习事件响应、使用真实工具并复盘流程缺口。具体故障注入方案必须按本系统风险和隔离条件设计。 |

## 未解决边界

- 没有统一的 GPU 稳定利用率、N+1 余量比例、KV cache 告警线、SLO 阈值或单位 token 成本；需由目标硬件、引擎版本、租户负载和业务合同实测确定。
- 不同引擎与版本的指标名称、定义、采样方式及默认值会变化；采用本地文档和固定版本发布资料复核，不把 vLLM 字段写成框架通用字段。
- 压测只有在请求样本、请求到达分布、缓存状态、模型、硬件拓扑、服务链路和测量口径接近目标生产环境时，才对容量估算有帮助。
