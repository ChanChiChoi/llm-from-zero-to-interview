# 第六章：可观测性、可靠性、成本与安全

AI Infra 的故障可能表现为队列变长、任务无法恢复、答案质量回归、成本上升、越权工具动作或敏感数据被不当记录。要支持判断和处置，系统必须在统一的 request/job、版本和权限语义下连接运行信号、业务结果与控制事件。

## 6.1 四类信号分别回答什么

- **Metrics**：数量、比例、分布与趋势，例如请求成功率、GPU 活动、队列等待和 p95。
- **Logs**：某次任务的详细错误、配置或执行结果。
- **Traces**：一次请求跨服务、队列、模型和工具的阶段路径。
- **Events**：发布、抢占、扩缩容、权限和策略等状态变化发生的时间。

四类信号互补。一个 p99 指标可以发现退化，trace 可定位阶段，log 可解释局部错误，release event 能说明系统在何时改变。

## 6.2 先定义要关联的实体和版本

训练平台可能需要 job、attempt、rank、checkpoint；推理平台需要 request、model call、tool call、state handle；发布平台需要 release、evaluation run 和 gate。为每类对象定义稳定 ID、owner、tenant、状态、版本和时间边界。

发布 revision 与 request/attempt 之间要可查询关联；否则系统虽然收集了大量日志和指标，仍无法回答一个具体任务经过什么配置、用了什么资源、为何失败。

## 6.3 Trace 连接跨服务执行路径

一次 Agent trace 可包含 gateway、router、retriever、model server、tool executor 和 evaluator 等 span。每个 span 记录开始/结束、状态、有限属性和必要事件；异步任务可通过 trace context、parent 或 link 关联，而不是假装整个任务都在一个同步调用栈里。

OpenTelemetry 将 Span 表示为一次操作，包含时间、属性、事件、链接与状态；Events 可携带时间戳和属性。[OpenTelemetry Tracing API](https://opentelemetry.io/docs/specs/otel/trace/api/)

## 6.4 从用户结果定义 SLI 与 SLO

机器健康不是用户目标。交互推理可分别度量可用性、TTFT/TPOT、任务成功、协议正确和安全结果；训练可度量任务完成、checkpoint 恢复、数据供给和队列等待；Agent 还要看工具结果、人工接管和副作用。

若一个测量窗口内有 $N$ 个符合统计条件的任务，其中 $N_{good}$ 个满足预先定义的结果条件，则：

$$
\mathrm{SLI}=\frac{N_{good}}{N}.
$$

分母、deadline、拒绝/取消如何计数及质量验收条件要随 SLI 一起定义。SLO 由服务方和使用方依据业务风险确定。Google SRE 的实践将 SLO 与错误预算用于影响变更和运维优先级；具体阈值需由产品目标决定。[Google SRE: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)

## 6.5 成本要和已验收结果一起看

成本 trace 按明确口径关联模型 usage、工具、检索、存储、GPU、失败尝试、人工和共享资源分摊。直接变量成本、分摊后的完整成本和业务风险估值应分开，避免一笔 GPU 账单在节点和任务层重复计入。

FinOps Foundation 建议把 AI 单位成本连接到 use case 的成功 outcome，并将变化报告成分布或范围；cost/token 仍适合定位资源效率，但不替代结果指标。[FinOps for AI Overview](https://www.finops.org/wg/finops-for-ai-overview/) 第48章负责整体成本治理，第63章定义 Reasoning/Agent 的任务级成功成本。

## 6.6 高基数与敏感数据采用不同存储路径

Metric 标签保持低基数并且非敏感，例如模型 revision、任务类型或长度桶；request id、原始 prompt、文档内容、工具参数和完整 URL 不应直接成为公开指标维度。

诊断所需的样本内容可放在有访问控制、脱敏、采样、保留和删除策略的独立 artifact 存储，通过 trace 引用回查。Hash 可以帮助关联内容，不能单独保证原文不可恢复或消除隐私风险。采样规则应保留错误、尾延迟、高风险和工具半成功等高诊断价值事件。

## 6.7 告警和事故响应要推动具体动作

事故处置顺序是确认影响、止血、定位、恢复、验证和复盘。缓解可以是回滚版本、关闭路由、降低并发、暂停任务、限制工具或进入人工路径；每个动作要说明作用范围、风险和解除条件。

告警应指向可执行的 runbook 和 owner。错误预算消耗加快时，团队可以减小变更、冻结高风险发布或降级流量。事故记录保留检测时间、用户影响、状态时间线、证据链接、临时措施、根因、回归样本和后续负责人。

## 6.8 故障演练检查恢复语义

推理演练可注入 worker 重启、KV/state 分配失败、策略服务超时、外部工具半成功、客户端断流和版本回滚；训练演练可注入 rank hang、抢占、checkpoint 部分写入和数据存储中断。

每项演练验证检测信号、用户可见行为、资源释放、数据一致性、是否可重试、恢复点和是否重复产生副作用。健康检查为绿色不代表故障路径正确。

## 6.9 Worked example：延迟改善但答案质量回退

某发布让 p99 TTFT 下降，同时固定评估集上的引用支持率下降。排查先对齐模型、模板、检索、索引、缓存和 verifier revision，再比较相同样本的逐项结果及租户/风险分桶。

如果只是平均值变好、关键租户变差，先停止扩大流量并按版本回滚或限制受影响路径。复盘后把错误样本、证据、控制点和回归验收条件绑定到新发布门禁；不能用更多监控面板替代需要修复的权限、版本或验证逻辑。

## 6.10 安全控制和供应链审计

身份认证、最小权限、租户隔离、secret、网络出口、模型访问、数据生命周期和高风险工具授权属于独立控制面。模型生成内容是待处理数据，不是权限凭证；写操作由执行器按策略校验主体、对象、动作、参数和审批。

发布清单应追踪容器、依赖、模型权重、tokenizer、adapter、策略、评估器和构建来源。NIST Generative AI Profile 将治理、预部署测试、内容来源与事件披露列为组织可采用的风险管理重点；它提供框架，不替组织定义具体合规要求。[NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)

## 6.11 让发布条件对应质量、安全和恢复

发布门禁至少检查目标任务质量、协议和兼容性、SLO、资源/成本边界、权限策略、事故回滚与在途请求处理。每项门槛都要对应测量窗口、版本和样本来源。模型平均分提高，不应覆盖安全拒绝错误或工具越权。

上线后继续检查漂移、错误样本、成本分布、权限拒绝、人工接管和恢复演练结果。变更后更新仪表盘和评估器并不够；要证明异常路径也符合状态和副作用契约。

## 6.12 复习与来源边界

练习：从一个 Agent 用户请求画出 trace；为成功率定义可复算分母；列出哪些字段可进 metric、哪些必须受控保存；设计策略服务不可用时读操作和写操作的处理差异；复盘一次质量变化但延迟改善的发布。

- [OpenTelemetry Tracing API](https://opentelemetry.io/docs/specs/otel/trace/api/)定义 span、event、attribute、link 和 status 等 tracing API 概念，不规定具体业务 schema。
- [Google SRE: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)介绍 SLO 告警和错误预算实践，不能替代本服务的目标设定。
- [FinOps for AI Overview](https://www.finops.org/wg/finops-for-ai-overview/)说明 AI 成本如何与 use case outcome 连接；具体成本按组织账单与分摊政策核算。
- [NIST Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)提供风险管理行动参考，不是法律解释或行业认证。

章节细分见本册[第44–51章](../目录.md)。指标和安全日志需要按具体业务敏感级别、产品协议及组织治理政策实施。
