# 第 26 册：隐私、血缘、数据整合与信任原始资料

更新时间：2026-12-23

## 1. 隐私工程

- 来源：[NIST Privacy Framework 1.1](https://www.nist.gov/privacy-framework/privacy-framework-11-privacy-risk-management-practices)
- 关键概念：可预测性、可管理性、可解关联性；可管理性包括细粒度收集、修改、删除和选择性披露。
- Memory 映射：用户需要能够理解系统保存什么、修改什么、删除什么、向谁披露什么；权限控制不应只停留在数据库 ACL。
- 新问题：记忆处理不可预测、删除不可验证、派生信息无法选择性披露、用户无法管理记忆用途。

## 2. 外部化记忆与删除信任

- 来源：[Explanatory machine learning for justified trust in human-AI collaboration](https://pmc.ncbi.nlm.nih.gov/articles/PMC9727201/)
- 关键发现：删除建议的接受度与解释和可验证性有关；删除外部文件不等于人脑自动忘记相关内容。
- Memory 映射：删除操作必须说明删除范围、传播状态和验证结果；外部数据删除与人的内部记忆变化不能混为一谈。
- 新问题：删除解释不可验证、删除建议被误信、外部删除与内部认知没有一一对应关系。

## 3. 数据血缘与异构数据整合

- 来源：[A Conceptual Framework of Data Readiness](https://pmc.ncbi.nlm.nih.gov/articles/PMC8294946/)
- 关键概念：数据质量、可用性、互操作性和 provenance 相互影响；provenance 要能追踪数据从哪里来、如何被处理、当前位于哪里。
- 来源：[An approach for semantic integration of heterogeneous data sources](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924686/)
- 关键概念：异构系统之间存在 schema、语义和映射差异，需要全局/局部视图、概念映射和语义对齐。
- Memory 映射：多来源记忆不能只靠 embedding 相似度合并；要记录 schema 映射、实体对齐、语义转换、版本和冲突。

## 4. 知识图谱的一致性与上下文

- 来源：[Knowledge graph augmentation: consistency, immutability, reliability, and context](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495951/)
- 关键概念：知识图谱需要关注一致性、不可变性、可靠性和上下文；新事实可能改变既有推理结果。
- 来源：[Knowledge Graphs: Opportunities and Challenges](https://pmc.ncbi.nlm.nih.gov/articles/PMC10068207/)
- 关键概念：时间知识、跨语言融合、实体匹配和不确定关系仍是开放问题。
- Memory 映射：结构化 Memory 的推理结果必须绑定上下文、时间、来源和不确定性，不能把图上的推断当作原始事实。

## 5. 人机信任与可解释操作

- 来源：[Explanatory machine learning for justified trust in human-AI collaboration](https://pmc.ncbi.nlm.nih.gov/articles/PMC9727201/)
- 关键发现：解释需要可验证，才能支持人对删除等 Memory 操作形成合理信任。
- Memory 映射：展示“为什么记住、为什么召回、为什么删除、删除到哪里”不是装饰性 UI，而是治理和验收的一部分。

## 6. 本批资料补出的工程命题

1. 隐私不只是保密，还包括可预测、可管理和可解关联。
2. provenance 必须贯穿原始数据、派生事实、推理结果、索引和外部引用。
3. 异构来源需要语义映射和版本化，不能只做相似度去重。
4. 删除必须有可解释、可验证的传播证明。
5. 知识图谱中的推断、补全和原始事实必须分层保存。
6. 用户信任应建立在可验证操作上，而不是系统自报“已删除”或“有依据”。

