# 第 26 册前期调研：具身、物质、生态与免疫 Memory 的迁移边界

日期：2026-12-24

本批次专门审查名称中含有“memory”但机制可能不同的领域，避免把跨学科类比误当成 AI Memory 设计证据。

## 1. 具身/身体 Memory

### 1.1 “身体记忆”是多义术语

- 来源：[Does Body Memory Exist? A Review of Models, Approaches and Recent Findings Useful for Neurorehabilitation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11201876/)
- 来源：[Expanded taxonomies of human memory](https://pmc.ncbi.nlm.nih.gov/articles/PMC13281061/)
- 回溯要点：身体记忆在现象学、具身认知、神经康复和创伤语境中含义不同，可能指身体表征、动作/技能倾向、情绪生理反应或身体作为记忆线索；“记忆储存在身体组织而非脑”是缺乏证据的强断言，不能把体验到的身体感觉直接当成外部事件证据。
- 可迁移启发：Memory 系统要区分显式可陈述内容、隐性操作倾向、身体/环境线索和主体对这些线索的解释；工具和 Agent 行为可能存在无法被文本完全描述的程序性残留。
- 不可迁移边界：不能据身体感觉、创伤叙事或“细胞记忆”类说法推断历史事实、诊断或软件存储机制。

## 2. 物质媒介与外部 Memory

### 2.1 物件不仅保存内容，也保存情境和意义

- 来源：[Memories for life: a review of the science and technology](https://pmc.ncbi.nlm.nih.gov/articles/PMC1578756/)
- 回溯要点：照片、笔记、个人物件、工作空间和档案可以作为事实、情绪、日期、地点、个人意义和社会记录的外部支撑；物质媒介的组织和标注会影响后续检索与解释。数字 Memory 还要面对多年甚至跨代的硬件/软件迁移、隐私和不同群体访问控制。
- 工程问题映射：外部 Memory 不只是内容库，还包括物件/文档的情境、注释、组织空间、访问关系和跨代可用性；数字化迁移不能只保留文本/向量。

## 3. 生态 Memory

### 3.1 历史扰动会改变系统未来的恢复响应

- 来源：[Climate change, ecosystems and abrupt change: science priorities](https://pmc.ncbi.nlm.nih.gov/articles/PMC7017767/)
- 来源：[Adaptive capacity in ecosystems](https://pmc.ncbi.nlm.nih.gov/articles/PMC6944309/)
- 回溯要点：生态记忆描述过去扰动留下的结构、组成和功能遗产如何影响后续恢复和适应；效果依赖扰动序列、空间背景、连通性和跨尺度关系，遗产消失的影响可能延迟暴露。
- 可迁移启发：Memory 系统应测试历史配置、缓存、策略和依赖遗产在环境变化/故障后是否产生延迟影响；恢复性不仅是立即重启成功。
- 不可迁移边界：生态群落的演化、繁殖和空间扩散不等于软件 Memory 的巩固；不能把生态韧性直接当成系统可靠性证明。

## 4. 免疫 Memory

### 4.1 免疫记忆和神经/软件记忆同名但机制不同

- 来源：[About Sleep's Role in Memory](https://pmc.ncbi.nlm.nih.gov/articles/PMC3768102/)
- 来源：[The immune system as a system of relations](https://pmc.ncbi.nlm.nih.gov/articles/PMC9513551/)
- 回溯要点：免疫记忆通过细胞群、抗原特异性、克隆扩增、迁移和再暴露后的更快/更强响应实现；与神经记忆有编码、巩固、再现等表面类比，但细胞机制、时间尺度、对象和状态空间不同。研究本身也提醒类比更多反映观察方式，不足以证明机制同构。
- 可迁移启发：可借鉴“重新暴露后的响应变化”“系统状态和历史刺激共同决定行为”“记忆有多层载体”这些抽象问题。
- 不可迁移边界：不能用免疫细胞、抗原特异性或生物巩固直接规定向量库、图谱或 Agent Memory 架构。

## 5. 本批次新增结论

1. 具身 Memory 可作为隐性技能、环境线索和行为倾向的研究入口，但不能作为身体存储历史事实的证据。
2. 物质媒介研究对外部 Memory 具有直接启发：内容、情境、物件关系、注释、组织空间和跨代可用性不可分开。
3. 生态 Memory 可启发“历史遗产导致延迟暴露”的故障测试，但不是软件机制的同构模型。
4. 免疫 Memory 可启发多载体、再暴露和响应变化问题，但不能直接迁移架构或评测。
5. “Memory”同名不代表对象、载体、主体、时间尺度和失败机制相同；必须先做术语和机制分解。

## 6. 工程本体补强建议

- `MEM-FUT` / `MEM-ORG`：加入隐性技能、环境线索和无法完全文本化的行为残留测试。
- `MEM-EXT` / `MEM-SRC`：保存物质/外部媒介的情境、注释、组织关系和迁移结构。
- `MEM-REL` / `MEM-CON`：加入历史遗产在环境变化、故障恢复和策略更新后的延迟影响测试。
- `MEM-DOM`：明确具身、生态、免疫等术语的不可直接迁移边界。

