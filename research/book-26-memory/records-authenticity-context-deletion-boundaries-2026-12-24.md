# 第 26 册前期调研：记录真实性、上下文连续性与删除边界

日期：2026-12-24

本批次通过档案与记录管理资料继续调研 Memory 的制度性边界，重点检查“保存一个文本”是否足以构成可靠记录，以及删除、修订、迁移和派生使用之间的冲突。

## 1. 记录的质量属性不是一个“可信度”字段

### 1.1 真实性、可靠性、完整性、可用性各自不同

- 来源：[Introducing the revised ISO 15489 Records management](https://www.ica.org/app/uploads/2024/01/ICA2016_P175_Cassie-FINDLAY_2016_Session9.4_P175-v3.pdf)
- 来源：[National Archives: Implementing Electronic Signature Technologies](https://www.archives.gov/records-mgmt/policy/electronic-signature-technology.html)
- 回溯要点：记录管理将 authenticity、reliability、integrity、usability 区分为不同属性。真实性关心记录是否确实是其声称的对象和来源；可靠性关心内容是否足以作为活动/事实的可信表示；完整性关心是否完整且未被未经授权地改变；可用性关心在需要时能否定位、读取、理解和使用。
- 工程问题映射：Memory 不能用单一 confidence 或 trust 字段覆盖这些属性；召回结果可能内容完整但来源不真，也可能来源可信但当前不可用。

### 1.2 记录包含内容、上下文、结构和管理轨迹

- 来源：[ICA Implementation Guidance for Requirements Module 3](https://www.ica.org/app/uploads/2023/12/8.-Implementation-Guidance-for-ICA-Req-Module-3.pdf)
- 来源：[NARA Metadata in Electronic Records Management](https://records-express.blogs.archives.gov/2016/11/21/metadata-in-electronic-records-management/)
- 回溯要点：数字记录的元数据不仅描述内容，还包含创建者、时间、来源/访问、技术格式、结构、版本、处理和保存信息；结构或关联关系丢失会损害记录的可靠性和真实性。
- 工程问题映射：摘要、导出、迁移和向量化必须验证上下文、结构和活动轨迹是否保持；“文本还在”不能作为迁移成功的充分条件。

## 2. 原件、注释与派生物的关系

### 2.1 修订不应覆盖原始记录

- 来源：[ICA Implementation Guidance for Requirements Module 3](https://www.ica.org/app/uploads/2023/12/8.-Implementation-Guidance-for-ICA-Req-Module-3.pdf)
- 回溯要点：对已固定记录进行授权注释或修改时，原始记录不应被无痕覆盖；新增内容、修订原因、授权和时间应作为新的版本或附加记录保存。
- 工程问题映射：用户更正、模型摘要、管理员注释、冲突版本和删除请求需要保持原始事件、派生解释和处理动作的层次，不应把现版本伪装为历史原始输入。

### 2.2 来源和结构决定可解释性

- 来源：[NARA Principles of Arrangement](https://www.archives.gov/research/alic/reference/archives-resources/principles-of-arrangement.html)
- 回溯要点：任意把记录从其创建和使用上下文中抽离并重新排列，可能遮蔽其证据意义；来源原则通过保留产生者和形成关系来维持解释框架。
- 工程问题映射：全局语义聚类、跨主体合并、按主题重排和摘要索引可能提高发现效率，却同时破坏原始活动/主体关系；系统应保留可回到原上下文的路径。

## 3. 保存与删除的制度冲突

### 3.1 不是所有记录都应永久保存

- 来源：[NARA Records Basics](https://www.archives.gov/records-mgmt/scheduling/basics)
- 来源：[NARA Record Values](https://www.archives.gov/records-mgmt/scheduling/values)
- 回溯要点：记录处置通常基于业务、法律、权利保护、历史/证据价值和管理需要；便利副本、重复副本和具有长期价值的原件可能有不同处置方式。数字化副本不自动消除原件的价值或处置要求。
- 工程问题映射：Memory 的保留/删除不能只由容量或最新访问时间决定；需要显式的目的、权利、风险、证据价值和授权处置策略。

### 3.2 删除请求可能涉及不同数据层

- 来源：[EDPS Generative AI Orientations, individual rights](https://www.edps.europa.eu/system/files/2025-10/25-10_28_revised_genai_orientations_en.pdf)
- 回溯要点：在生成式 AI 场景，个人权利请求可能分别涉及训练数据、后训练数据、用户输入和模型输出；不同层的识别、访问、更正和删除影响不同，不能把删除一个数据点等同于所有模型能力都已改变。
- 工程问题映射：Memory 删除必须明确覆盖原文、派生摘要、嵌入、索引、缓存、日志、模型/提示状态和下游副本中的哪些层；“本地删除成功”不能直接宣称“系统已忘记”。
- 边界：该指导针对特定机构和法律框架，不能直接替代所有法域的法律意见；这里仅抽取数据层分离和处理链审计方法。

## 4. 本批次新增的待研究问题

1. **可信度多维性**：真实性、可靠性、完整性和可用性不能压成一个置信度。
2. **上下文结构是证据的一部分**：创建者、活动、关系、版本和管理轨迹丢失会改变意义。
3. **原始输入与派生解释分层**：注释、摘要、纠正和冲突版本不能无痕覆盖原始记录。
4. **重排的语义代价**：全局聚类或跨主体合并可能提高发现，却破坏来源和活动上下文。
5. **保留不是越久越好**：处置策略应考虑目的、权利、证据价值、风险和重复性。
6. **删除是分层承诺**：原文、派生物、索引、缓存、日志、状态和外部副本需要分层声明处置结果。
7. **数字化不等于原件等价**：转换、摘要和复制可能丢失原件的结构、物理或来源证据。

## 5. 工程本体补强建议

- `MEM-SRC`：从单一 provenance 扩展为真实性、可靠性、完整性、上下文和可用性多维记录。
- `MEM-UPD` / `MEM-FOR`：原始版本、注释、修订、删除和派生传播分层处理。
- `MEM-EXT` / `MEM-REL`：迁移、导出、恢复和第三方处理必须校验结构、元数据和关联关系。
- `MEM-PRI` / `MEM-OPS`：删除和保留声明按数据层、处理器、用途和授权记录可验证状态。

