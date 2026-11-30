# 数据集版本与治理：工程记录证据（2026-11-27）

核验日期：2026-11-27。本文仅记本次核对的来源、版本、范围和证据边界；章节审阅与正文采纳情况记录在 `progress/`。

## 可机器读取的数据集描述

- **Croissant 1.1：** [MLCommons 规范](https://docs.mlcommons.org/croissant/docs/croissant-spec-1.1.html)标注版本 1.1，发布日期为 2026-01-29；规范使用 JSON-LD 描述数据集、资源、记录结构和语义，也展示通过外部词汇记录 provenance 与使用条件的方式。
- **可支持的工程说明：** 规范建议使用 W3C PROV-O 关系表达来源、生成活动和责任主体，也允许在 Dataset、FileObject、RecordSet 或 Field 层记录相关描述。`usageInfo` 可引用使用条件词汇，ODRL 可表达更复杂的许可与约束。
- **边界：** Croissant 是元数据描述格式；其规范明确外部词汇由消费者解释。由此可知，写入一个字段本身不能证明字段真实、授权判断正确或使用系统已经强制执行策略。这是从格式定位和消费者职责作出的工程边界判断，不是对任一 Croissant 实现的实测。

## 血缘与运行事件

- **W3C PROV：** [PROV Overview](https://www.w3.org/TR/prov-overview/) 为 2013-04-30 发布的 Working Group Note，说明 provenance 用实体、活动和参与人员/代理的信息描述数据或对象如何产生，并用于异构系统间交换；[PROV-O](https://www.w3.org/TR/prov-o/) 将 Entity、Activity 和 Agent 等作为起点概念，并提供派生、生成和责任关系。
- **OpenLineage：** [官方 Object Model](https://openlineage.io/docs/spec/object-model/) 在核验时显示版本 1.55.0。RunEvent 记录运行时 Job 状态及相关输入/输出 Dataset；JobEvent 记录作业的静态属性和声明输入/输出；DatasetEvent 记录 schema、owner 或文档等数据集元数据。JobEvent 和 DatasetEvent 属于设计时信息，不能代替具体 run 的实际读写观察。
- **边界：** PROV 和 OpenLineage 提供 provenance 语义或事件表达，单凭事件图不能证明对象内容正确、hash 已在读取时核验、权限系统确实拒绝了越权动作，或删除请求已经覆盖所有派生对象。

## 数据与流水线版本工具

- **DVC：** [当前官方 User Guide](https://doc.dvc.org/user-guide)说明 DVC 可通过 Git 跟踪元文件，并将大型数据放在独立 cache/remote 中；文档也说明 DVC 的流水线面向数据科学与建模，缺少一些高级任务执行监控、错误处理和恢复能力。
- **证据边界：** DVC 的文档支持其工具范围和机制描述，不支持“安装了 DVC 就自动实现端到端治理或严格可复现”的结论。权限、事件、对象存储策略和训练运行引用仍需按具体系统验证。

## 文档框架与风险框架

- **Datasheets for Datasets：** [arXiv:1803.09010 v8](https://arxiv.org/abs/1803.09010v8)最后修订于 2021-12-01，论文建议记录数据集动机、组成、采集过程、推荐用途等，以改善创建者与使用者沟通。
- **Model Cards：** [arXiv:1810.03993 v2](https://arxiv.org/abs/1810.03993v2)最后修订于 2019-01-14，发表于 FAT* 2019；论文建议模型发布附带适用条件、评估结果和相关说明，以提高透明度。
- **NIST AI RMF：** [NIST 官方页面](https://www.nist.gov/itl/ai-risk-management-framework)将 AI RMF 标注为自愿使用，并说明 AI RMF 1.0 正在修订；页面列出 2024-07-26 发布的 NIST AI 600-1 Generative AI Profile。
- **证据边界：** 论文提供文档问题框架，NIST 提供风险管理资源；它们不自动核实当前数据事实、许可、权限或发布结论。页面中的版本和修订状态以本次访问日期为准。

## 删除请求法律文本入口

- **来源：** EUR-Lex [Regulation (EU) 2016/679 Article 17](https://eur-lex.europa.eu/eli/reg/2016/679/art_17/oj) 及法规《官方公报》[全文 PDF](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX%3A32016R0679)。本次核对 Article 17 的适用条件及例外，并查阅 Article 19 对适用删除/更正/限制处理情形通知接收方的规定。
- **证据边界：** 法律文本不能仅凭标题被解释成对所有数据、模型或请求都适用同一工程动作。具体主体、用途、合法依据、例外、期限和模型层补救由适用的法律与项目事实决定；本文不构成个案法律意见。
