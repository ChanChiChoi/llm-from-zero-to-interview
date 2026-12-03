# 大模型系统设计面试：册级定位研究证据

检索与核对日期：2026-12-01

## 研究范围

围绕大模型系统设计面试教材的册级定位，检查通用系统设计面试资料如何描述开放题和练习结构，当前公开的 AI 系统架构框架覆盖哪些跨系统设计维度，以及 2026 年推理架构研究是否出现足以改变本册主题边界的设计问题。以下资料用于形成领域地图和后续章节检索入口，不证明某一种教材顺序更有效，也不表示所有资料都已用于书稿正文。

## 来源与发现

### 通用系统设计面试的任务结构

- **System Design Primer — “How to approach a system design interview question”**：<https://github.com/donnemartin/system-design-primer/blob/master/README.md#how-to-approach-a-system-design-interview-question>。访问日期：2026-12-01；读取仓库 README 中 interview preparation、题目处理步骤和案例目录。它把面试描述为开放讨论，并给出需求与假设、高层设计、核心组件、规模化/瓶颈与取舍等组织路径，另以多种系统题练习。它支持“共通方法加多案例练习”是一种公开可见的课程组织方式；它是社区学习资源，不能单独证明面试评分标准或学习效果，也不代表所有公司的面试流程。

### AI 系统架构质量属性

- **AWS Well-Architected Generative AI Lens**：<https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/>。页面标记修订日期为 2025-11-19；访问日期：2026-12-01。指南覆盖运营、安全、可靠性、性能效率、成本和可持续性，并涉及从范围界定、模型选择到部署和持续改进。它是 AWS 框架及服务语境中的设计建议，可用来发现生成式 AI 系统的检查维度，不是跨厂商标准或性能比较。
- **AWS Well-Architected Agentic AI Lens — Design principles**：<https://docs.aws.amazon.com/wellarchitected/latest/agentic-ai-lens/design-principles.html>；**Appendix A: Best practice reference**：<https://docs.aws.amazon.com/wellarchitected/latest/agentic-ai-lens/appendix-a.html>。访问日期：2026-12-01。页面涉及有界职责、端到端 trace、版本化行为、按风险配置人工监督、明确契约、最小权限、持久消息、幂等步骤、checkpoint 恢复和失败演练。这些内容表明 Agent 题型要连同状态、权限、质量、可观测性和恢复一起分析；它们是厂商指南，不能据此推导多 Agent 优于单 Agent，或所有实践在每个系统都必要。
- **Google Cloud Well-Architected Framework: AI and ML perspective**：<https://docs.cloud.google.com/architecture/framework/perspectives/ai-ml>。页面注明最近复核日期为 2026-10-29；访问日期：2026-12-01。它按运营、安全、可靠性、成本、性能等方面组织 AI/ML 架构建议。此框架支持将 AI 特有问题与通用质量属性交叉检查；具体产品推荐仍有 Google Cloud 语境，不能作为厂商中立的规范性要求。

### Agent 评估的可观测对象

- **OpenAI API: Evaluate agent workflows**：<https://developers.openai.com/api/docs/guides/agent-evals>。访问日期：2026-12-01。官方指南把 trace 用于检查模型调用、工具调用、guardrail 和 handoff，并建议把观察到的失败转为可重复测试。它支持系统评估不仅可以看最终文本，也可关注中间行为与流程节点；这是官方产品工作流示例，不足以证明具体 grader 或产品是唯一/普遍方案。

### 推理系统中出现的架构决策

- **Demystifying the Design Space and Best Practices for Heterogeneous LLM Inference and Serving**：<https://arxiv.org/abs/2606.29708>。arXiv 预印本，2026-06-29 发布；访问日期：2026-12-01，阅读论文正文。该文从 accelerator、precision、interconnect、workload/stage pressure 和 KV residency 等维度分析异构 prefill-decode 服务，并将资源放置、Runtime KV State 表示与传输、KV 所有权和生命周期列为相互关联的边界决策。文章是设计空间分析与部署建议，包含受控测量、源码检查和产业观察；它不是一种新 serving 架构的普遍性能证明，相关数字须按论文的硬件、模型、负载和方法核对。
- **FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving**：<https://arxiv.org/abs/2611.07542>。arXiv 预印本，2026-11-05 发布；访问日期：2026-12-01，本轮仅核对摘要。摘要提出面向长上下文服务的 host-DRAM KV cache offloading 架构，并指出 HBM 占用、主机到设备传输和延迟之间的设计问题。该来源只作为后续推理平台章节的候选入口；未读全文和实验细节，不据此采用性能结论或方案优劣判断。

## 可支持的综合认识

上述资料共同提供了册级设计地图：面试回答需要把需求、负载与假设连接到架构、瓶颈、质量属性和取舍；大模型系统还需显式处理 token/媒体负载、模型阶段、推理状态、Agent 中间行为、评估反馈以及相应的成本、权限和失败路径。系统设计案例适合让同一套推理能力迁移到不同业务和平台场景。

系统设计面试资料与云架构框架属于不同证据角色：前者展示公开的学习组织和答题方法，后者展示厂商如何组织架构关注点，论文展示具体研究设计与结果。它们不能互相代替，也不能证明本册读者的困难、最佳章序或教学效果。章级结构和正文研究仍需逐主题核验。
