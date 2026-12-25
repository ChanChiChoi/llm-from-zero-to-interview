# 第十一册第一章：系统设计方法结构研究

研究与核对日期：2026-12-01

## 研究问题与范围

针对大模型系统设计面试的通用方法章，核对公开面试训练材料如何组织需求澄清、估算、接口/数据、架构和深入讨论；核对 SRE 资料对服务目标、指标、过载与取舍的描述；补充生成式 AI 系统层面的质量属性和适合初学者的系统化解释入口。此研究用于确定知识层次和检索抓手，不声称某种答题步骤或教学顺序对所有公司、读者或题目普遍有效。

## 面试训练和组织材料

- **System Design Primer — “How to approach a system design interview question”**：<https://github.com/donnemartin/system-design-primer/blob/master/README.md#how-to-approach-a-system-design-interview-question>。维护者/来源：Donne Martin 的公开社区仓库；访问日期：2026-12-01，阅读 README 的面试方法、估算提示和配套题目录。该材料把开放题组织为先明确用例、约束和假设，再建立高层设计、深入核心组件、识别瓶颈并讨论扩展与取舍；另列不同系统练习题。它支持一种“通用方法加多场景练习”的公开组织实例，不能证明雇主统一采用这一顺序或其学习效果。
- **Hello Interview — “System Design Delivery Framework”**：<https://www.hellointerview.com/learn/system-design/in-a-hurry/delivery>。来源：面试训练机构的课程页；访问日期：2026-12-01，阅读其需求、非功能要求、容量估算、核心实体、API、数据流、高层设计和 deep dive 章节。此框架把实体/API 放在高层架构之前，并将估算表述为按需使用：当数量会影响设计选择时计算，不为产出一串无后续用途的数字而估算。它证明公开课程之间可以采用不同的步骤粒度和顺序，不是关于所有面试官或候选人行为的实证研究。
- **SysDesignPrep — “How to run a system design interview”**：<https://sysdesignprep.com/guides/interview-framework>。来源：面试训练网站；访问日期：2026-12-01，阅读该指南的 45 分钟安排、需求、估算、架构、深入讨论和 wrap-up。它给出一套具体时间盒，并以故障、放大负载、备选方案和监控作为深入讨论内容。这是该指南的训练建议；页面没有给出足以验证普遍评分标准或教学成效的研究设计。

## 服务目标、容量与过载资料

- **Google SRE — “Service Level Objectives”**：<https://sre.google/sre-book/service-level-objectives/>。作者 Chris Jones、John Wilkes、Niall Murphy、Cody Smith；Google SRE 公开教材；访问日期：2026-12-01，阅读指标术语、服务类别和指标聚合部分。该章将 SLI 定义为服务表现某方面的定量测量，讨论延迟、错误率、吞吐等常见指标，并强调指标选择要对应用户关心的行为；它指出流量突发、尾延迟和正确性可能被粗粒度平均值掩盖。该来源支持定义和指标选择原则，不替特定系统确定 SLO 阈值。
- **Google SRE — “Production Services Best Practices”**：<https://sre.google/sre-book/service-best-practices/>；**“Handling Overload”**：<https://sre.google/sre-book/handling-overload/>。访问日期：2026-12-01，阅读 overload、降级和重试相关段落。资料讨论过载时返回较轻但仍有用的响应、负载卸载、队列/超时管理，以及重试引发流量放大和级联故障的风险。前者记载 Google 的服务经验；具体措施仍须依据工作负载、失败语义和资源约束判断，不构成对所有服务的同一操作规程。

## 大模型系统的架构与解释材料

- **AWS Well-Architected Generative AI Lens**：<https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/>；**Design principles**：<https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/design-principles.html>。页面标记修订日期 2025-11-19；访问日期：2026-12-01，阅读生成式 AI 生命周期和原则。框架将运营、安全、可靠性、性能效率、成本和可持续性作为跨阶段设计关注点；其生成式 AI 例子绑定 AWS 生态，且属于设计建议，不证明不同厂商实现具有相同特性或效果。
- **Eugene Yan — “Patterns for Building LLM-based Systems & Products”**：<https://eugeneyan.com/writing/llm-patterns>。作者 Eugene Yan；发布于 2023-07-30；访问日期：2026-12-01，阅读目录和评估、RAG、缓存、guardrails、defensive UX、用户反馈的组织方式。文章把这些作为 LLM 产品的不同系统模式，提供问题—模式—代价的实践解释入口。它适合发现教学主题关系和案例检索词；年代较早，模型、框架、接口、性能和评测主张须回到原始资料或当前版本核验。

## 可支持的结构认识

这些来源支持把方法章的知识任务组织为：明确系统要交付的用户行为与边界；识别会改变设计的工作负载和服务目标；只估算能够影响资源或方案选择的关键数量；将约束映射到接口、组件、数据流、状态和责任边界；检查质量、安全、可靠性、成本与故障语义；比较备选设计并在假设改变时回到前述决策。训练材料给出的阶段顺序并不完全相同，因此结构应教会读者使用这些设计能力，而不是把某个时间盒或步骤清单当成唯一有效的算法。

大模型语境还要求将“请求成功”和“任务正确”分开，关注输入/输出长度、内部模型调用放大、会话与 KV 状态、质量评估、工具副作用及模型/提示/检索器版本变化。SRE 服务目标、AI 架构指南和实践者文章分别提供指标、质量属性和 LLM 产品模式的检索入口；它们的来源角色不同，不能互相替代。实际章节范围与后续系统案例的主讲边界仍需依据全册正文逐章对照。

## 正文精修补查：机制与工程边界

本轮联网核验日期：2026-12-01。检索入口包括 Google SRE 公开教材、AWS Well-Architected 官方指南、OpenTelemetry 语义约定和相关系统论文；检索词围绕 service level indicators/objectives、overload/cascading failures、GenAI telemetry privacy、PagedAttention/FlashAttention、agent idempotency/recovery。以下核验用于本章正文中的方法说明，不决定本册或章节结构。

- **Google SRE：《Service Level Objectives》**：<https://sre.google/sre-book/service-level-objectives/>。读取 SLI、SLO、SLA 和常见服务指标段落。该章把延迟、错误率和吞吐列为常见指标，并区分目标与包含用户后果的服务协议。本章据此解释术语，但示例系统的阈值仍应由业务目标和观测数据确定。
- **Google SRE：《Production Services Best Practices》《Handling Overload》《Addressing Cascading Failures》**：<https://sre.google/sre-book/service-best-practices/>；<https://sre.google/sre-book/handling-overload/>；<https://sre.google/sre-book/addressing-cascading-failures/>。读取容量计划、降级、负载卸载、重试放大和级联故障相关段落。资料支持以现实负载压测容量、为过载定义较弱但仍有用的服务行为，并关注重试对下游负载的放大；具体降级条件需按任务质量和风险设定。
- **PagedAttention**：Woosuk Kwon 等，<https://arxiv.org/abs/2309.06180>，本轮核对摘要。论文研究 LLM serving 中 KV Cache 随请求动态变化时的内存管理、碎片和共享；本章只用它界定 serving 内存管理关注点，不外推论文的吞吐提升到其他模型/硬件/负载。
- **FlashAttention**：Tri Dao 等，<https://arxiv.org/abs/2205.14135>，本轮核对摘要。论文将方法描述为 IO-aware exact attention，通过 tiling 减少 GPU HBM 与片上 SRAM 之间的数据读写。本章将其与 KV Cache 管理区分，只介绍问题层次，不复述论文性能数字。
- **AWS Well-Architected Generative AI Lens**：<https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/>。官方页面说明其覆盖 scoping 到持续改进阶段，并按运营、安全、可靠性、性能效率、成本和可持续性等支柱组织建议；该指南属于 AWS Well-Architected 语境，正文明确标为设计参考而非中立性能标准。
- **AWS Agentic AI Lens：Implement idempotent task execution patterns**：<https://docs.aws.amazon.com/wellarchitected/latest/agentic-ai-lens/agentrel06-bp04.html>。读取确定性幂等键、执行前查询已有结果、跨工作流传播键等指导。本章用它支持“写操作重试要有幂等语义”的工程建议，并说明这是厂商架构指南，业务系统仍须提供并验证实际契约。
- **OpenTelemetry GenAI attributes**：<https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/>。官方页面标示 GenAI 属性已迁移至单独语义约定仓库，并提醒输入消息可能含个人或其他敏感信息。本章据此建议遥测按隐私策略采集、截断或脱敏，不把完整消息默认写入 trace。

面试组织样本仍沿用本文件前述 System Design Primer、Hello Interview 和 SysDesignPrep 的页面核对记录。它们说明公开训练材料对阶段顺序和时间盒的安排存在差异，只支持“方法应可调整”的组织判断，不证明特定答题顺序普遍提升面试表现。
