# 数据集版本与治理：工程证据记录

检索日期：2026-12-01。用于第九册第十一章正文精修。记录正式研究、标准、法律原文和官方工具说明能支持的内容及边界；没有审计本地系统，也没有给出法律判断。

## 数据集说明与模型说明

- **来源：** Gebru et al., “Datasheets for Datasets,” [arXiv 正式页面](https://arxiv.org/abs/1803.09010)；Mitchell et al., “Model Cards for Model Reporting,” [arXiv 正式页面](https://arxiv.org/abs/1810.03993)。
- **阅读范围：** 摘要与论文提出的文档目的。
- **来源支持：** 前者提出用结构化说明改善数据集创建者与使用者之间的沟通；后者提出用模型卡描述模型的用途、评估和限制。
- **边界：** 文档框架帮助组织信息，不会核验某个项目中的来源、授权、数据状态或模型表现。实际声明仍要引用对应版本和评估证据。

## Croissant 1.1：可交换的数据集元数据

- **来源：** MLCommons, [Croissant Format Specification 1.1](https://docs.mlcommons.org/croissant/docs/croissant-spec-1.1.html)。页面标注版本 1.1、发布日期 2026-01-29。
- **阅读范围：** 简介和 responsible AI/provenance 说明。
- **来源支持：** 规范提供机器可读的数据集描述词汇，目标包括数据发现、可移植性与复现，并提供 provenance、usage conditions 等表示机制，构建于 PROV-O、ODRL 等标准之上。
- **边界：** 元数据格式帮助交换和解释描述，不会自动验证记录真实、批准使用或在存储系统执行访问/删除策略。落地时仍需核对实现与实际对象。

## PROV 与 OpenLineage：描述来源和运行事件

- **来源：** W3C [PROV Overview](https://www.w3.org/TR/prov-overview/)；OpenLineage [Object Model](https://openlineage.io/docs/spec/object-model/)，检索时文档版本为 1.55.0。
- **阅读范围：** PROV 的实体、活动和参与者概念；OpenLineage 的 Job、Run、Dataset 与运行期事件说明。
- **来源支持：** PROV 用于表达产生某个对象时涉及的实体、活动和责任主体等 provenance 信息；OpenLineage 通过 Job、Run、Dataset 及事件观察数据在流水线中的创建和转换。
- **边界：** 标准或事件协议规定如何表示关系，不保证生产系统完整发出事件，也不验证字段内容正确。工程验收需用实际对象、处理器版本和运行记录回放。

## NIST AI RMF：自愿使用的风险管理框架

- **来源：** NIST [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)。
- **阅读范围：** 官方框架介绍页。
- **来源支持：** NIST 将 AI RMF 说明为供组织自愿使用的风险管理框架。页面在检索日说明 AI RMF 1.0 正在修订，并列有 Generative AI Profile 等相关材料。
- **边界：** 框架提供风险管理语言和参考实践，不是本地系统通过审计的证据，也不自动构成法律义务履行证明。对版本状态有要求时应再次查看官方页面。

## GDPR Article 17：删除权原文入口

- **来源：** 欧盟《通用数据保护条例》Article 17，[EUR-Lex 官方法规页面](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng/)。
- **阅读范围：** Article 17 标题、适用条件和与该条相连的例外结构。
- **来源支持：** 条文规定在列出的条件下，数据主体可请求删除其个人数据；条文也规定了不适用该删除权的情形和其他条件。
- **边界：** 该条不是所有数据、所有主体或所有模型场景的统一技术指令。具体法律义务、例外、期限及模型层补救需由适格责任人结合适用法域判断；数据工程只能记录对象范围、执行状态与证据边界。

## 工程使用方式

本章的 manifest 字段、血缘事件、权限负向检查、删除请求状态和发布门禁是便于项目回放的教学设计，不是上述来源共同定义的强制 schema。对工具或标准的引用只说明可参考的表示方式；对实际项目的完成情况，必须另有版本、日志、抽样和责任人证据。
