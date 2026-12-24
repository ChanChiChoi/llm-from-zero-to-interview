# 第 26 册：人类 Memory 跨领域原始资料索引

更新时间：2026-12-23

## 使用说明

本文件保存跨领域调研来源、摘要级回溯信息和待检验的映射线索。当前首先用来源帮助发现 Memory 本身的问题，不要求每条资料都能映射成 AI 工程问题，也不以“天然失真”为唯一关注点。它不是书稿正文，不把单篇研究直接转换成产品结论；后续需回到原文，记录研究对象、范式、限制条件及其对 Memory 问题地图的贡献，再单独判断能否迁移到 AI Memory。

## 1. 神经科学：记忆的阶段与可塑性

### 1.1 Engram neurons: Encoding, consolidation, retrieval, and forgetting of memory

- 来源：[PMC10618102](https://pmc.ncbi.nlm.nih.gov/articles/PMC10618102/)
- 领域：神经科学、记忆痕迹、编码、巩固、检索、遗忘。
- 回溯要点：把记忆看成编码、巩固、检索和遗忘相互作用的多阶段过程；不同阶段的神经机制不能混为一个“存储模块”。
- 工程映射：区分“未编码”“已编码但未巩固”“已存在但未召回”“已被遗忘/不可见”；为每个阶段记录状态和证据。

### 1.2 Understanding the dynamic and destiny of memories

- 来源：[PMC8783376](https://pmc.ncbi.nlm.nih.gov/articles/PMC8783376/)
- 领域：记忆再激活、再巩固、消退和遗忘。
- 回溯要点：记忆被重新激活后，可能发生再巩固、消退或遗忘；结果受重新激活时长、记忆强度和新旧信息不匹配程度影响。
- 工程映射：`recall`、重排、摘要和用户纠正可能不是纯读操作；需要明确是否会产生再巩固副作用，以及如何保留旧版本和回滚。

### 1.3 Function and mechanisms of memory destabilization and reconsolidation after retrieval

- 来源：[PMC7167366](https://pmc.ncbi.nlm.nih.gov/articles/PMC7167366/)
- 领域：再巩固边界条件。
- 回溯要点：记忆检索不总会导致记忆不稳定；存在由检索时长、记忆年龄、强度和新旧信息不匹配决定的边界条件。
- 工程映射：不能假设每次读取都应该更新记忆，也不能假设每次更新都能安全覆盖旧内容。

### 1.4 Dimensions and mechanisms of memory organization

- 来源：[PMC8416710](https://pmc.ncbi.nlm.nih.gov/articles/PMC8416710/)
- 领域：多个记忆的组织、相似性、时间邻近和干扰。
- 回溯要点：相近时间或概念相似的学习事件可能互相干扰，也可能形成组织化结构；第二个事件可能破坏或强化第一个事件。
- 工程映射：相似事件合并/隔离不是固定规则，需要测试情境、时间、主体和任务目标。

### 1.5 Sleep-dependent memory consolidation and reconsolidation

- 来源：[PMC2680680](https://pmc.ncbi.nlm.nih.gov/articles/PMC2680680/)
- 领域：睡眠、离线巩固、重组。
- 回溯要点：记忆会在编码后继续稳定、增强、整合和重塑；“巩固”不是一次写入后的静态状态。
- 工程映射：后台巩固是资源分配、风险控制和版本发布问题，不只是队列任务。

## 2. 认知心理学：记忆的错误与检索限制

### 2.1 The seven sins of memory

- 来源：[PMC8285452](https://pmc.ncbi.nlm.nih.gov/articles/PMC8285452/)
- 领域：消退、心不在焉、阻塞、错误归因、暗示性、偏差、持续性。
- 回溯要点：记忆错误既包括信息变弱，也包括来源错配、外部暗示、当前偏见和不受控制的持续回忆。
- 工程映射：把“错误”拆为存储缺失、检索失败、来源错误、外部污染、当前偏差和敏感内容持续暴露。

### 2.2 Retrieval-induced forgetting

- 来源：[PubMed 23687918](https://pubmed.ncbi.nlm.nih.gov/23687918/)
- 领域：检索诱发遗忘、竞争抑制。
- 回溯要点：对某些相关内容进行反复检索可能降低竞争内容未来被回忆的概率。
- 工程映射：访问频率和排序反馈可能让某些记忆越来越容易被召回，其他正确记忆越来越难出现。

### 2.3 Overgeneral autobiographical memory

- 来源：[PMC3246105](https://pmc.ncbi.nlm.nih.gov/articles/PMC3246105/)
- 领域：自传体记忆、具体事件与概括记忆。
- 回溯要点：具体经历可能被压缩为类别、模式或模糊时期；过度概括与具体事件检索失败有关。
- 工程映射：一次行为不能直接升级为永久偏好；摘要层必须保留事件层、适用范围和例外。

## 3. 语言与对话：共同基础和语境

### 3.1 Memory and Common Ground Processes in Language Use

- 来源：[PMC5813694](https://pmc.ncbi.nlm.nih.gov/articles/PMC5813694/)
- 领域：语言使用、共同基础、对话记忆。
- 回溯要点：对话依赖双方认为“共同知道”的信息；共同基础来自文化共知、共同处境和对话中已交换的信息。
- 工程映射：Agent 需要区分用户明确提供、双方已经确认、系统单方面推断和文化常识；共同基础不能直接等于租户共享记忆。

## 4. 社会与集体记忆

### 4.1 Collective memory: between individual systems of consciousness and social systems

- 来源：[PMC10603192](https://pmc.ncbi.nlm.nih.gov/articles/PMC10603192/)
- 领域：集体记忆、共享记忆、协作记忆、社会框架。
- 回溯要点：集体记忆不是一个超越个体的单一数据库；它涉及个体作为群体成员或互动参与者形成的记忆，并通过社会框架选择记住和忘记什么。
- 工程映射：组织 Memory 需要保留主体、视角、权限和形成过程，不能把“组织版本”当成无冲突真相。

### 4.2 Mnemonic convergence in social networks

- 来源：[PMC4961177](https://pmc.ncbi.nlm.nih.gov/articles/PMC4961177/)
- 领域：社会网络、共同回忆、记忆趋同。
- 回溯要点：对话网络结构会影响群体成员记忆的重叠；共同回忆可能选择性强化一部分内容、削弱另一部分内容。
- 工程映射：多个 Agent 复制同一内容不代表来源独立；共享 Memory 可能产生传播性污染和群体确认偏差。

### 4.3 Silence is not golden: A case for socially shared retrieval-induced forgetting

- 来源：[PubMed 17680945](https://pubmed.ncbi.nlm.nih.gov/17680945/)
- 领域：对话中的选择性复述、社会共享检索诱发遗忘。
- 回溯要点：实验发现，听者听到说话者选择性回忆部分相关材料后，也可能更难回忆未被提及的相关材料；这里的核心是相关内容的可访问性下降，不是听者必然把内容归给错误来源。
- 工程映射：群体摘要、轮次有限的多方协作或高频召回可能让未被提及的异议/例外逐渐不可见；与 `MEM-SOC-003` 的社会传播/群体趋同相连，但必须和 `MEM-SRC-001/002` 的来源错配、来源独立性分开测试。
- 证据边界：受控实验的材料、互动方式和效应不能直接等同于长期组织记忆；迁移为系统压力测试假设，不当作同等效应的证明。

## 5. 分布式认知与外部化

### 5.1 Supporting Cognition With Modern Technology

- 来源：[PMC9329671](https://pmc.ncbi.nlm.nih.gov/articles/PMC9329671/)
- 领域：分布式认知、认知卸载、AI 增强认知。
- 回溯要点：认知过程可以在内部资源和外部工具之间分配，分配取决于任务成本、工具可靠性和个体策略。
- 工程映射：Memory 服务是外部认知资源，不应假设它替代所有脑内或业务系统功能；必须定义依赖、失效和降级。

### 5.2 Outsourcing Memory to External Tools: A Review of Intention Offloading

- 来源：[PMC9971128](https://pmc.ncbi.nlm.nih.gov/articles/PMC9971128/)
- 领域：意图外包、提醒、外部工具依赖。
- 回溯要点：外部工具可以提高任务表现，但外部存储失效时，内部可能只保留低价值信息；外包行为受元记忆判断影响。
- 工程映射：保存“信息在哪里”不能替代保存可恢复的来源、快照、版本和依赖说明；外部系统不可用时要有降级路径。

## 6. 当前研究缺口

本批资料还不能直接回答：

1. 人类实验中的记忆机制如何定量迁移到 LLM/Agent Memory。
2. 哪些脑启发机制在工程上真的优于原始消息检索。
3. 再巩固、模式完成、集体记忆是否需要独立软件模块，还是可由数据模型和评测覆盖。
4. 认知卸载的收益和风险如何转化成企业 Memory 的 SLO、权限和恢复指标。
5. 人类记忆的适应性错误，哪些应该保留为产品能力，哪些在企业系统中必须禁止。


## 7. 身份、自传体记忆与社会叙事

### 7.1 Complexities of human memory

- 来源：[PMC6200104](https://pmc.ncbi.nlm.nih.gov/articles/PMC6200104/)
- 回溯要点：自传体记忆与信念系统、概念自我和社会情境相互作用；记忆持续被重构以形成连贯的自我叙事。
- 工程映射：系统不能把阶段性行为直接固化成身份属性；身份相关记忆需要时间范围、来源、反例和可撤销性。

### 7.1a The identity function of autobiographical memory: Time is on our side

- 来源：[PubMed 12820827](https://pubmed.ncbi.nlm.nih.gov/12820827/)
- 领域：自传体记忆与身份的双向关系。
- 回溯要点：综述指出当前自我观、信念和目标会影响对过去自我及事件的回忆/评价，而对个人过去的记忆又会反过来影响当前自我观；叙事连贯或有利于当前自我的动机可能参与重构。
- 工程映射：当前身份摘要或目标可能回头改变旧事件的解释，再由这些解释强化后续身份摘要，形成时间反馈环；这不同于单次摘要压缩或标签固化，映射到 `MEM-ORG-003`，并与 `MEM-UPD-002` 的冲突保留、`MEM-SRC-001` 的事件来源回溯联测。
- 证据边界：该综述研究人类自传体记忆和身份，不证明软件会以同样机制重构数据；迁移的是“当前解释可能反馈影响过去表示”的失真假设。

### 7.2 Neural substrates of the self-memory system

- 来源：[PMC6870171](https://pmc.ncbi.nlm.nih.gov/articles/PMC6870171/)
- 回溯要点：个人记忆可区分为具体事件、个人事实和概念自我等不同抽象层次。
- 工程映射：事件层、个人事实层和身份摘要层不应混成一个记忆类型；高层身份摘要必须可回溯到支持它的事件。

### 7.3 Collective memory and social systems

- 来源：[PMC10603192](https://pmc.ncbi.nlm.nih.gov/articles/PMC10603192/)
- 回溯要点：集体记忆连接过去、现在和未来，在当前社会框架中持续重写；记住和忘记都受身份与群体框架影响。
- 工程映射：组织记忆中的“官方版本”是带权力和治理过程的产物，不应伪装成无主体事实。

## 8. 前瞻记忆与未来意图

### 8.1 Prospective memory assessment

- 来源：[PMC9366850](https://pmc.ncbi.nlm.nih.gov/articles/PMC9366850/)
- 回溯要点：前瞻记忆包括事件触发和时间触发两类；自我报告与实际表现可能不一致，评估应考虑任务成本、在线表现和生态有效性。
- 工程映射：计划/提醒系统必须区分意图、触发条件、执行状态、取消、迟到和重复触发，不能只把意图存成文本。

## 9. 事件、因果与时间结构

### 9.1 Event perception and event memory in real-world experience

- 来源：[PMC12290826](https://pmc.ncbi.nlm.nih.gov/articles/PMC12290826/)
- 回溯要点：现实事件由子事件构成，预测、因果连接、时间情境和先验知识共同组织事件记忆；时间先后和因果关系不是同一件事。
- 工程映射：Memory 要区分事件边界、子事件、时间顺序、因果推断和叙事顺序，不能从相邻发生直接推出因果。

## 10. 数字时代的中介记忆

### 10.1 Memory in the digital age

- 来源：[PMC10509603](https://pmc.ncbi.nlm.nih.gov/articles/PMC10509603/)
- 回溯要点：集体记忆通过物质记录和媒介表达被观察、保存和传播；数字媒介会参与建构而不只是被动存储。
- 工程映射：日志、文档、摘要、搜索结果和 Memory API 都会塑造后续记忆，不能假设记录只是中性容器。

## 11. 隐私工程与合理信任

### 11.1 NIST Privacy Framework 1.1

- 来源：[NIST Privacy Framework 1.1](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.40.pdf)
- 回溯要点：隐私风险管理包括数据最小化、用户控制、去标识化、处理偏好和比例性评估。
- 工程映射：Memory 的隐私不只是保密，还包括可预测性、可管理性、可撤回性、用途限制和风险—收益比例。

## 12. 跨学科问题发现：发展、司法、教育、档案与文化记忆

本节按“对 Memory 系统的注意事项”收集跨领域材料，不把这些学科都改写成认知记忆理论，也不把某学科的结论直接当作 AI 系统设计定律。

### 12.1 Memory Studies 的领域边界

- 来源：[Memory Studies Association: About the MSA](https://www.memorystudiesassociation.org/about_the_msa/)
- 资料类型：学术领域/专业社群范围说明，不是单项经验研究。
- 回溯要点：记忆研究横跨心理、社会、历史、政治、人类学、考古、哲学、文学，以及博物馆、媒介、口述史、遗产、档案和电影研究，并延伸到技术、艺术与政治实践。
- 系统问题映射：不能把“跨学科”缩成“神经科学 + 心理学”；还要检查记录制度、媒介传播、权力、文化差异和实践场景如何影响保存、检索、解释与遗忘。
- 证据边界：该页面用于界定领域入口，不证明某个工程机制或解决方案有效。

### 12.2 发展心理学与生命周期

- 来源：[The Development of Autobiographical Memory](https://doi.org/10.1146/annurev.psych.121208.131702)
- 资料类型：Annual Review of Psychology 综述。
- 回溯要点：自传体记忆在儿童与青少年阶段逐渐发展，受到连续自我、社会互动和文化情境影响；记忆表达能力和叙事方式并非对所有人、所有年龄都相同。
- 系统问题映射：对儿童、老年人、认知状态变化者或代理用户，不能默认同一种授权、纠错和确认交互；生命周期变化也可能要求重新评估主体、监护/代理关系、用途和历史记忆的可见范围。
- 证据边界：发展研究不能直接推出具体产品的年龄阈值或法律授权规则；这些需按部署地和权威规则另行核实。

### 12.3 老化与临床相关差异

- 来源：[The relationship between autobiographical memory, cognition, and emotion in older adults: a review](https://pubmed.ncbi.nlm.nih.gov/28895783/)
- 来源：[Autobiographical event memory and aging: older adults get the gist](https://pubmed.ncbi.nlm.nih.gov/36195539/)
- 来源：[Stability and malleability of emotional autobiographical memories](https://doi.org/10.1038/s44159-024-00312-1)
- 来源：[Transdiagnostic distortions in autobiographical memory recollection](https://www.nature.com/articles/s44159-023-00148-1)
- 来源：[Key concepts, methods, findings, and questions about traumatic memories](https://doi.org/10.1002/jts.23164)
- 回溯要点：老化可能改变事件细节与概括信息的可访问性；情绪性自传体记忆会持续且可变；不同群体和状态不能用同一检索表现或确定性假设描述。
- 系统问题映射：区分“用户没记得/没确认”“系统没召回”和“事实不存在”；对敏感或高影响内容避免从记忆推诊断、避免以概括画像覆盖具体来源，并允许用户控制是否展示、纠正或升级人工复核。临床资料提醒有些记忆可能非自愿出现并带来强烈影响；但研究存在异质性，不能据系统记录判断个体是否受创或患病。
- 证据边界：这些综述不能为 AI 诊断或个体认知能力判断背书；系统应避免将一般群体发现用于未经验证的个体推断。

### 12.4 司法与证人记忆

- 来源：[The cognitive science of eyewitness memory](https://doi.org/10.1016/j.tics.2025.01.008)
- 资料类型：Trends in Cognitive Sciences 综述，2025 年 7 月。
- 回溯要点：记忆证据的可靠性与是否受污染密切相关；早期、未污染的首次提取与之后受到暗示/反馈影响的报告不应混为一谈。
- 系统问题映射：保存原始陈述及时间顺序；将原始输入、系统抽取、用户确认、后续修正分层；不可把多次复述当作独立佐证，也不能让系统生成的摘要反向改写原始证据。
- 证据边界：法证识别任务与一般用户偏好记忆并不等同；这里只迁移污染控制、来源分层和时间留痕的设计提醒，不迁移具体准确率结论。

### 12.5 教育、检索练习与迁移

- 来源：[Transfer of test-enhanced learning: Meta-analytic review and synthesis](https://pubmed.ncbi.nlm.nih.gov/29733621/)
- 来源：[Retrieval practice and verbal-visuospatial transfer: From memorization to inductive learning](https://doi.org/10.1016/j.jml.2022.104365)
- 回溯要点：检索练习可能产生迁移，但迁移取决于练习与目标任务的关系；“能复述/能取回”不等于能在新情境中正确应用。
- 系统问题映射：不要只用记忆命中率、重复访问次数或用户点击作为有效性指标；需评测跨场景迁移、错误记忆是否被重复强化、长期任务收益和副作用。
- 证据边界：教育研究中的学习任务和实验条件不能直接等同于 Agent 任务；迁移指标需在目标应用中重新验证。

### 12.6 档案与记录管理

- 来源：[NARA Knowledge Area 1: Records Management Overview](https://www.archives.gov/files/records-mgmt/training/ka1-guide.pdf)
- 来源：[A metadata model for authenticity in digital archival descriptions](https://doi.org/10.1007/s10502-023-09422-w)
- 资料类型：美国国家档案与记录管理局（NARA）记录管理培训材料，引用记录管理标准特征。
- 回溯要点：可信记录系统需要在生命周期中维持真实性、可靠性与完整性，并能说明记录所代表的活动/事务/决定及系统控制。
- 系统问题映射：Memory 不只要保存内容和来源 ID，还要保留必要上下文、结构、生成/变更历史、授权与处理轨迹；导出、迁移、摘要和重建不能静默破坏记录含义或可验证性。
- 对应框架：NARA 材料转述 ISO 15489 的可信记录特征为真实性、可靠性、完整性和可用性，并要求在记录生命周期中维护这些特征。
- 证据边界：这是记录管理规范视角，不代表所有 Memory 对象都必须作为正式档案，也不替代部署地的记录保留义务分析。
- 回溯补充：数字档案描述研究指出，格式/系统转换若丢失元数据会破坏上下文和意义；来源关系、版本、创建/修改者、描述历史和记录生命周期信息都可能是核验可信性所需的线索。

### 12.7 生态系统、免疫与身体相关的“记忆”

- 来源：[Changing disturbance regimes, ecological memory, and forest resilience](https://doi.org/10.1002/fee.1311)
- 来源：[A guide to adaptive immune memory](https://doi.org/10.1038/s41577-024-01040-6)
- 来源：[Expanded taxonomies of human memory](https://doi.org/10.3389/fcogn.2024.1505549)
- 回溯要点：生态学的“记忆”常指历史扰动留下的信息/物质遗产，它们会影响系统在后续扰动中的恢复力，且遗产弱化的后果可能延迟暴露；免疫记忆是细胞/抗原特异的适应系统，不等同于心理或情景记忆。扩展人类记忆分类也区分脑记忆、身体/社会/技术外部化和其他生物系统，并提醒相同术语不能证明机制相同。
- 系统问题映射：生态视角可作为“历史遗留依赖 + 当前状态变化 + 延迟暴露”的压力测试提醒，例如模型、schema、权限或外部依赖变化后，某些旧派生物/缓存/工作流才暴露风险；这映射到 `MEM-CON-003`、`MEM-EVL-002`、`MEM-REL-003`，不另造主问题。免疫记忆只用于提醒特异性、交叉反应和上下文依赖可能共存，不迁移其细胞机制。
- 证据边界：这是跨领域的设计启发，不构成认知记忆与生态/免疫机制等价的证据；未经独立工程验证，不据此决定系统架构。

### 12.8 本批新增注意事项

1. 个体能力、叙事方式和授权关系会随生命周期与情境变化，系统不能把一次确认永久泛化。
2. 原始输入、系统解释、确认和后续影响要分层，避免后续提示/摘要污染首次记录。
3. 记忆“被检索到”不等于“能迁移到新任务并正确使用”；检索本身也可能改变未来可访问性。
4. 记录的真实性、可靠性、完整性和上下文结构应跨更新、迁移、导出、删除和恢复持续可验证。
5. 文化/档案/媒介领域提醒：保存和分类不是中性动作；纳入、排除、命名和传播会塑造集体记忆，需要来源、主体、视角与争议状态。
6. 对临床或高敏感场景，系统应把研究发现转为安全边界和复核要求，不做未经验证的诊断或个体心理推断。
7. 历史遗留依赖可能直到模型、权限或外部环境变化后才显现；长期评测应包含延迟暴露和扰动后恢复，而不仅做静态数据一致性检查。

### 12.9 本轮场景化审计资料：文化、临床、能力变化、教育与可访问性

- 来源：[NARA: Implementing Electronic Signature Technologies](https://www.archives.gov/records-mgmt/policy/electronic-signature-technology.html)；[NARA: Knowing Your Records](https://www.archives.gov/records-mgmt/scheduling/knowing)
- 领域：档案治理、记录真实性与公共记忆的制度边界。
- 回溯要点：可信记录不仅要求内容未被篡改，还要求能说明创建者、活动/事务、上下文、结构、关联记录和生命周期控制；“保留了文本”不等于保留了可解释的记录。
- 系统问题映射：增加“内容仍在但活动上下文、关系结构或控制证据丢失”的迁移/导出/重建反例，归入 `MEM-SRC-004`、`MEM-EXT` 和 `MEM-FOR`；文化和公共记忆场景还要测试谁决定分类、命名、保留和删除，归入 `MEM-SOC-002`、`MEM-HCI-003`。
- 来源：[APA: Professional Practice Guidelines for Working with Adults with Complex Trauma Histories](https://www.apa.org/practice/guidelines/adults-complex-trauma-histories.pdf)
- 领域：临床心理、创伤知情交互与高敏感记忆。
- 回溯要点：复杂经历可能与当前行为、情绪和自我叙事发生多种关系，不能由单一记忆记录推出诊断或确定的因果解释；高敏感内容的呈现需要情境、风险和人工支持边界。
- 系统问题映射：增加“系统主动呈现敏感记忆，用户无法预览、隐藏、暂停或升级人工”的反例，归入 `MEM-RET-003`、`MEM-PRI-002`、`MEM-HCI-001/003`；禁止把 Memory 推断直接升级为诊断、风险标签或事实裁决。
- 来源：[W3C: WCAG 2.2](https://www.w3.org/TR/WCAG22/)；[W3C: Help the user stay safe](https://www.w3.org/WAI/WCAG2/supplemental/patterns/o4p11-user-safety/)
- 领域：认知可访问性、人因和安全控制。
- 回溯要点：可访问性不只是提供按钮，还包括可理解的风险说明、可感知的状态、错误纠正、替代呈现和不把认知负担转嫁给用户；涉及敏感信息时需要使用户知情并保持控制。
- 系统问题映射：增加“只有复杂确认流程或默认勾选才能控制记忆，能力/语言/设备变化后用户实际失去撤回能力”的反例，归入 `MEM-HCI-001/003`、`MEM-PRI-001/002`、`MEM-DOM`；验收要测试真实可控性，不只测试接口是否存在。
- 来源：[IES: Resolve to Study Effectively in 2018](https://ies.ed.gov/learn/blog/resolve-study-effectively-2018)；[WWC Quick Review of Retrieval Practice](https://ies.ed.gov/ncee/wwc/Docs/QuickReview/rp_062811.pdf)
- 领域：教育心理、检索练习与跨情境迁移。
- 回溯要点：检索与交错练习可能提升保持和应用，但效果依赖练习与目标任务的关系；复述、点击或重复访问不能单独证明新情境中的正确迁移。
- 系统问题映射：增加“Memory 命中率提高但在新任务中套用错误偏好，且重复召回进一步强化错误”的反例，归入 `MEM-EVL-003`、`MEM-RET-003`、`MEM-CON`；评测必须包含延迟保持、跨情境迁移、错误强化和任务副作用。

本轮场景化审计没有发现必须新增根问题编号的机制；它们分别压测来源/上下文保全、敏感内容控制、主体授权可用性、检索动力学与生态有效性。上述来源用于回溯和边界核验，不把档案规范、临床指南、可访问性指南或教育实验直接当作 AI Memory 的架构定律。

### 12.10 本轮扩展：Memory 的功能、类型、边界与适应性代价

- 来源：[Why Forget? On the Adaptive Value of Memory Loss](https://pubmed.ncbi.nlm.nih.gov/26385996/)；[Failures of memory and the fate of forgotten memories](https://www.sciencedirect.com/science/article/pii/S1074742721000484)
- 领域：遗忘的适应性、记忆失败与情境更新。
- 回溯要点：遗忘不只是存储失败，也可能支持抽象、自动化、情绪调节和对当前环境的适应；失败可能来自干扰、线索不足、时间间隔、替代记忆或主动抑制，不能都解释为“数据被删除”。
- Memory 问题映射：需要区分保留与遗忘的价值冲突、当前有效性与历史完整性的冲突、可访问性下降与真正消失、主动抑制与被动衰退；这属于 Memory 本身的问题轴，暂不预设其对应某种软件机制。
- 来源：[Stanford Encyclopedia of Philosophy: Memory](https://plato.stanford.edu/entries/memory/)；[Quo vadis ‘episodic memory’?](https://www.sciencedirect.com/science/article/pii/S0028393220300324)
- 领域：记忆概念、类型学与哲学边界。
- 回溯要点：情景、语义、程序、前瞻、自传体和工作记忆之间存在有用区分，但它们并非互不相干的独立仓库；例如个人经历可能被抽象成语义知识，未来计划又依赖多种记忆/想象过程。什么算“记忆”、什么算知识、习惯、技能或外部记录，本身就是理论和实践问题。
- Memory 问题映射：不能把类型标签直接当作系统模块边界；要审计类型混合、跨层转换、同一内容在不同主体/情境下的不同状态，以及分类失败造成的遗漏或错误处理。
- 来源：[The reality of collective memory](https://www.sciencedirect.com/science/article/pii/S2352250X25001708)；[Three Facets of Collective Memory](https://doi.org/10.1037/amp0000938)
- 领域：集体记忆、分布式/扩展记忆与本体边界。
- 回溯要点：集体记忆既可以指群体成员共享的记忆，也可指分布在个人、文物、制度和社会实践中的记忆性结构；不同学科对“集体是否真的记忆”存在争论，不能把个人记忆机制直接放大到组织或社会。
- Memory 问题映射：需要分别研究个人记忆、共同记忆、组织记忆、制度记录和外部认知支架的主体、载体、责任与连续性；“谁在记忆”“记忆存在哪里”“何时算记住”不能默认只有一个答案。
- 来源：[A taxonomy of prospection](https://pmc.ncbi.nlm.nih.gov/articles/PMC4284580/)
- 领域：面向未来的认知、模拟、预测、意图和计划。
- 回溯要点：未来思考包含模拟、预测、意图和计划等不同活动，不能把未来导向的内容简单视为过去事实的另一种检索；未来记忆还涉及可能性、目标、时间、行动和不确定性。
- Memory 问题映射：Memory 研究应单独审计过去记录与未来意图的边界、计划改变后的旧意图、可能性与事实的混淆，以及“记住”与“促成行动”的不同目标。

本轮扩展的结论：背景调研必须同时覆盖 Memory 的功能性、适应性、分类争议、主体边界、外部化形态和价值冲突，不能只围绕错误/失真建立问题清单。以上材料用于扩展 Memory 本身的问题地图，尚不等于 AI 工程设计结论。

### 12.11 本轮来源：多系统、元记忆、外部化与未来意图

- 来源：[Memory Part 1: Overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC7965175/)
- 资料类型：医学/神经科学概览文章。
- 回溯要点：记忆不是单一过程，而是多个功能系统的协同；显性记忆可再分情景和语义，非显性记忆包含技能学习、启动和条件作用。不同系统既有差异，也在日常任务中协同工作。
- Memory 问题映射：需要审计“一个 Memory”是否只是多个不同系统的统称；可陈述的事实、可再体验的事件、可展示的技能和无意识影响不能用同一成功标准衡量。
- 边界：医学概览用于建立类型问题，不把脑区或生物机制直接转成软件模块。

- 来源：[Memory function and supportive technology](https://pmc.ncbi.nlm.nih.gov/articles/PMC3874241/)
- 资料类型：认知老化与辅助技术综述/章节。
- 回溯要点：情景记忆具有时间和地点组织，语义知识往往脱离具体学习时间；程序记忆体现为技能；前瞻记忆可能在“何时记得”或“要做什么”任一环节失败，外部提醒会改变任务表现。
- Memory 问题映射：区分内容保持、时间触发、行动内容、技能表现和来源时间标签；一个内容在情景层、语义层和程序层的可访问性可能不同。
- 边界：辅助技术场景说明外部提示能改变表现，不证明内部记忆已经改变。

- 来源：[Differential Compromise of Prospective and Retrospective Metamemory Monitoring](https://pmc.ncbi.nlm.nih.gov/articles/PMC4958575/)
- 资料类型：临床神经心理学研究。
- 回溯要点：元记忆包括对自身记忆能力的认识、监控和控制；“我将来能认出来吗”的预测与“我刚才答得有多确定”的回顾性信心并不完全相同，监控能力可能与实际记忆表现分离。
- Memory 问题映射：Memory 本身不仅有内容状态，还有对内容的可知性、信心、可访问性预测和控制策略；信心、可用性判断和实际正确率必须分开研究。
- 边界：临床样本不能直接代表一般人群，但足以提醒“记忆状态的自我判断”是独立问题。

- 来源：[A role for metamemory in cognitive offloading](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838677/)
- 资料类型：实验研究与计算模型。
- 回溯要点：人们是否把信息外包给工具，部分取决于对自己记忆能力和外部存储收益的判断；元记忆判断会影响保存、查阅和依赖外部工具的策略。
- Memory 问题映射：外部记忆不是中性容器；外部化会改变主体对“我是否记得”“是否需要检查”“工具是否可靠”的判断，并可能造成依赖、忽视或错误的内部能力估计。
- 边界：实验中的外部存储任务不等于企业 Memory 服务，但提供了研究“外部化—元记忆—依赖”关系的入口。

- 来源：[Outsourcing Memory to External Tools: A Review of Intention Offloading](https://pmc.ncbi.nlm.nih.gov/articles/PMC9971128/)
- 资料类型：意图外包综述。
- 回溯要点：人们会在内部记忆与外部提醒之间分配未来意图；这种选择受任务、提醒可靠性、成本和个体判断影响。日常记忆失败中，延迟意图失败是重要组成部分。
- Memory 问题映射：过去信息的保存和未来行动意图的保存不是同一个问题；“记住提醒”还不等于“在正确时间完成行动”，外部提醒也有失效、过载、错时和依赖风险。
- 边界：综述关注人类意图，不等同于 Agent 的任务调度正确性；这里只扩展 Memory 的功能和边界问题。

- 来源：[The cognitive neuroscience of constructive memory: remembering the past and imagining the future](https://pmc.ncbi.nlm.nih.gov/articles/PMC2429996/)
- 资料类型：认知神经科学综述。
- 回溯要点：过去回忆和未来想象在构造过程中存在重叠，部分记忆失真可能来自支持未来模拟的构造性能力；记忆并非只承担被动保存历史的功能。
- Memory 问题映射：必须区分历史陈述、未来模拟、预测、计划和可能性评估；同一“回忆式”表达不能自动视为过去发生过的事实。
- 边界：这是认知机制层面的综述，不能直接决定 AI 系统应该如何表示过去与未来。

本轮资料使 Memory 问题地图增加四条基础边界：多系统协同而非单一存储、内容与元记忆分离、内部记忆与外部化策略相互影响、过去事实与未来意图/模拟不可混为一类。它们先作为 Memory 背景问题保留，尚不提前转成工程编号。
