# 数据工程回归诊断与来源追踪证据

**核阅日期：** 2026-11-27  
**范围：** 数据配比实验的条件、训练数据的运行级可见性、模型输出来源标签与工程 lineage 的差别，以及数据版本工具的职责边界。本文记录外部事实和来源边界，不记录章节修改过程。

## DataComp-LM 的混合实验

- **来源：** Jeffrey Li 等，*DataComp-LM: In search of the next generation of training sets for language models*，[arXiv HTML](https://arxiv.org/html/2406.11794)，版本 v4。
- **核对位置：** §4.5、Table 6、§6 Conclusion and limitations。
- **来源支持的事实：** 在 1B-1x 设置下，作者将 67% Common Crawl 与 33% Wikipedia、Books、Stack Exchange、arXiv 和 GitHub 等来源混合。Table 6 报告 C4 Core 从 23.7 变为 25.9（+2.2），DCLM-baseline Core 从 31.1 变为 29.9（-1.2）。
- **证据边界：** 这是特定语料、采样比例、模型规模、训练配方和评测下的结果。作者说明受算力限制，只能逐项消融设计维度，未充分覆盖更大模型和随机种子变化；结果不能推出同一配比对所有基底数据都有效。

## OLMo 的训练数据顺序与 batch 可见性

- **来源：** Dirk Groeneveld 等，*OLMo: Accelerating the Science of Language Models*，[arXiv HTML](https://arxiv.org/html/2402.00838)，版本 v4。
- **核对位置：** §3.3 Data 与 §5 Artifacts Released。
- **来源支持的事实：** 作者从 Dolma 的 2T-token 样本构造训练数据，在每份文档末尾加入 EOS，再把连续 2048-token 块组成训练实例；每次训练使用相同打乱顺序。论文称发布工件可重建数据顺序和每个训练 batch 的精确组成，并提供检查各训练步骤见到数据的工具。
- **证据边界：** 这是 OLMo 实际发布的特定工件能力。其他训练系统能否达到相同追踪粒度，取决于当时保存了哪些快照、采样状态和运行日志；不能从模型权重单独反推出完整输入历史。

## DebugLM 的学习式来源标签

- **来源：** Wenjie Jacky Mo 等，*DebugLM: Learning Traceable Training Data Provenance for LLMs*，[ACL Anthology 正式论文页](https://aclanthology.org/2026.emnlp-main.182/)及[正式论文 PDF](https://aclanthology.org/2026.emnlp-main.182.pdf)，EMNLP 2026，页 4168–4182。
- **核对位置：** §2 方法、§3.1 实验设置、§3.2 Tracing Provenance。
- **来源支持的事实：** 方法训练模型在 debug 前缀存在时生成回答及数据集来源标签；论文测试 Llama-3-8B、Qwen-3-8B 与五个指定数据集，并以来源标签 exact match 定义其 Tracing Success Rate。论文还研究按预测标签触发的测试时定向拒答。
- **证据边界：** 标签是模型学习并生成的来源线索，不是系统对输入数据的密码学记录、逐样本 lineage 或因果证明。结果绑定论文中的模型、训练阶段、数据集和评估协议，不取代来源 manifest、训练运行记录、受控对照或独立任务评估。

## DVC 与 OpenLineage 的工程对象

- **DVC 官方文档：** [User Guide](https://doc.dvc.org/user-guide)说明 DVC 通过 Git 可跟踪的元数据文件管理数据引用、pipeline 和实验，数据内容存放在缓存或远端存储；其文档也说明该工具不替代 Git，并且不提供高级 pipeline 监控、错误处理和恢复能力。它描述的是工具功能与工作流，不证明任何项目的数据授权、隐私或全链路治理已经合格。
- **OpenLineage 官方规范：** [Object Model](https://openlineage.io/docs/spec/object-model/)将 `RunEvent` 描述为运行时作业状态事件，将 `JobEvent` 和 `DatasetEvent` 描述为设计时元数据更新。该区分有助于说明“定义了什么作业/数据集”与“某次运行实际发生了什么”不是同一层证据；采用规范本身也不保证事件完整或内容真实。

## 过滤规则的覆盖风险案例

- **来源：** Jesse Dodge 等，*Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus*，[arXiv HTML](https://arxiv.org/html/2104.08758)，v2。
- **核对位置：** §5.1–§5.3、§6。
- **来源支持的事实：** 对 C4 英文语料特定 blocklist 的抽样和分析发现，该规则会排除一些非色情的医疗、科学、法律和政治文本；按研究者采用的方言分类器估计，African American English 和 Hispanic-aligned English 文档被排除的比例高于 White-aligned English 文档。
- **证据边界：** 这些结论针对该语料、该 blocklist、抽样方法和分类器，不能直接量化其他过滤规则的影响，也不证明所有质量过滤都会产生同样结果。它支持对过滤器做分领域抽样审计的必要性，不提供通用阈值。

## 用于初学者讲解的实践材料

DVC User Guide 和 OpenLineage Object Model 都直接说明可追踪对象、元数据文件与运行事件的关系，可支持“固定训练输入—区分流程定义和运行记录—检查实际消费对象”的实操讲解路径。它们是工具/规范文档，不是学习效果研究；因此该讲解组织是依据主题机制做的教学选择，不宣称已被实证证明适合所有读者。
