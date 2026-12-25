# 第13章 Reward Model 人工评估来源血缘研究记录

## 检索信息

- 检索日期：2026-12-15
- 任务：核对人工 preference evaluation 的来源、处理过程和产物之间如何留存可复核关系。
- 本记录只存外部标准/项目文档中的新知识和适用边界；本项目具体 schema、字段和目录取舍见 `progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md`。

## 来源与证据

### W3C PROV

- [PROV Overview](https://www.w3.org/TR/prov-overview/)，W3C Recommendation Note，2013-04-30。
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/)，W3C Recommendation，2013-04-30。
- PROV 将 provenance 用于描述实体、活动和参与者之间的来历关系；PROV-O 提供以 `Entity`、`Activity`、`Agent` 表达这些关系的 OWL 本体，包含活动使用/生成实体及参与者关联等关系。
- 适用判断：候选 JSONL、approval sidecar、review summary、evaluation JSONL、RM audit 可视为相互关联的工件；数据审核、导出和审计可视为产生或检查工件的活动。该概念支持显式记录工件来源和处理关系。
- 边界：本项目的轻量 JSON 字段不实现 PROV-O，也不符合 PROV 互操作要求；PROV 本身不验证文件内容正确、签名有效或审核者真实身份。

### OpenLineage

- [Object Model](https://openlineage.io/docs/spec/object-model/)，OpenLineage 官方规范文档，访问日期 2026-12-15。
- [Job Facets](https://openlineage.io/docs/spec/facets/job-facets/)，OpenLineage 官方规范文档，访问日期 2026-12-15。
- OpenLineage 的事件模型区分 job、run、dataset 与 facets；作业/运行与输入、输出数据集相连，facets 可附加来源代码位置、版本等元数据。
- 适用判断：训练/评估数据集的身份、候选构建代码版本、执行 run 和审计输出之间应能互相定位。由此可检查 RM evaluation row 所引用的候选与审批文件是否就是产出该评估导出的那一组文件。
- 边界：本地脚本没有实现 OpenLineage event、job namespace 或 dataset facet；此处只借用其“运行—输入—输出—代码版本”的记录思路。OpenLineage 元数据也不等于授权签名或 holdout 保密证明。

### NIST Digital Signature Standard

- [FIPS 186-5: Digital Signature Standard](https://csrc.nist.gov/pubs/fips/186-5/final)，NIST，2023-02-03 发布，访问日期 2026-12-15。
- NIST 将数字签名用于检测未经授权的数据修改并认证签名者身份；签名校验还依赖相应的公钥与验证过程。
- 适用判断：本项目 RL admission sidecar 中的 `reviewer_alias`、`reviewed_at`、文件 SHA-256 与明确的反馈来源字段提高了审批记录的可读性和工件绑定能力，但本地流程没有签名生成/验证及 reviewer 公钥管理，因此不能将它描述为签名认证、身份认证或不可否认性证明。
- 边界：此处只用来区分普通审阅字段与数字签名，不要求本地教学项目引入密钥基础设施，也不证明人工判断正确或 holdout 已被封存。

## 本项目适配结论

将 RM audit v0.3 设计为跨工件一致性审计：重算候选文件、approval sidecar、review evidence 与评估 JSONL 的 SHA-256；核验 review report 登记的导出 hash、行数和 family 数；逐 pair 比对 split 资格、人工选择、prompt、chosen/rejected 文本和完整候选 lineage。报告只陈述它检查到提交工件之间的一致性，不声称认证 reviewer 身份或证明 holdout 被封存。

此实现是本项目实践合同，不是对 W3C PROV 或 OpenLineage 的实现，也不能由引用这些标准推出评估数据真实、标签正确或模型具备泛化能力。
