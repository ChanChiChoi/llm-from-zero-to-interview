# 第二十五册第21章：过程监督与 PRM 证据记录（2026-12-10）

## 范围

记录过程监督、PRM 标签/评估边界，以及在 Qwen 序列分类头上实现小型判别式 scorer 的官方接口依据。当前证据用于支撑工程实验和限定结论；不代表本项目已经得到客服任务数据、模型效果或业务规则批准。

## 来源与可支持结论

| 来源 | 核验内容 | 可支持的写作结论 | 适用边界 |
| --- | --- | --- | --- |
| OpenAI, [“Let’s Verify Step by Step”](https://cdn.openai.com/improving-mathematical-reasoning-with-process-supervision/Lets_Verify_Step_by_Step.pdf) | 过程标签对候选解答步骤提供正/负/中性反馈；论文在其 MATH 设定中比较过程与结果监督，并以逐步正确性分数聚合候选解答。 | 终局正确性和中间步骤正确性是不同监督信号；逐步分数可以用于候选解答排序。 | 论文任务、模型、标注协议和评估均为数学推理实验；其结果不证明客服流程 PRM 一定更优，也不验证本项目构造的步骤。分数乘积是该论文的一种聚合方法，不应被描述为通用校准概率。 |
| OpenAI, [PRM800K 官方仓库](https://github.com/openai/prm800k) | 仓库数据说明与标注说明，包括 800K 步骤级反馈、rating 含义、标注/质控字段和 split 说明；公开样例 schema 还展示 labeler UUID、timestamp、generation、共享质控样例、初筛、步骤标签、总耗时和 finish reason 等记录。 | PRM 数据应记录题目/轨迹、步骤、反馈来源和审核信息；标签数值需要按具体合同解释。便于人工复核的视图可以把问题、候选、逐步标签和审阅上下文放在同一处，同时保留规范数据与审批血缘。 | 仓库中的 `0` 表示步骤没有构成错误、但没有推进解题；本项目内部合同把 `0` 留给“无法裁定并从二元训练排除”。二者语义不同，不可只按整数值直接合并。公开数据 schema 是实例，不是统一企业 schema，也不规定本项目审核包的 UI 或审批流程。 |
| Wang et al., [“ProcessBench: Identifying Process Errors in Mathematical Reasoning”](https://arxiv.org/abs/2412.06559) | 论文对 PRM 错误定位进行评估，讨论跨难度/任务泛化和自动步骤标签方法的偏差风险。 | PRM 不应只用训练分布内逐步分类指标验收；应检查首错定位和新家族泛化。 | 论文对象是数学推理 benchmark 与特定模型，不能直接量化客服轨迹的错误率或选型。 |
| Setlur et al., [“MATH-SHEPHERD: A Label-Free Step-by-Step Data Construction Method for Mathematical Reasoning”](https://aclanthology.org/2024.acl-long.510.pdf) | 自动构造数学步骤标签的生成与验证流程。 | 自动标签必须由任务结构和可验证信号约束；“能自动生成标签”本身不等于标签可靠。 | 其方法围绕数学答案/步骤验证建立，不能自动决定企业政策、客服身份/权限或安全步骤的正确性。 |
| Hugging Face Transformers, [Sequence classification task documentation](https://huggingface.co/docs/transformers/en/tasks/sequence_classification) | `AutoModelForSequenceClassification` 与标签配置的官方任务接口。 | 小型过程判别器可用序列分类头预测步骤正确/错误，而不必让模型生成一段自由文本评分理由。 | 本章是小型判别式工程适配，不复现论文的 PRM 架构/数据规模；需在固定模型版本和目标容器中检查实际接口。 |
| Hugging Face PEFT, [Troubleshooting adapters](https://huggingface.co/docs/peft/main/developer_guides/troubleshooting) | 对随机初始化模块及 `modules_to_save` 的 PEFT 保存/加载说明。 | Qwen sequence classifier 的新建分类头需要保持可训练并随 LoRA adapter 保存；本实现对 `score` 模块作显式保留和运行前断言。 | 文档解释通用 PEFT 行为；`score` 名称须以目标模型实现为准，不能将其泛化到所有模型分类头。 |
| Qwen, [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 模型卡、权重与使用方式。 | 作为本项目小模型 PRM/ORM 演示的 pinned 起点之一。 | 选取该模型是工程资源约束下的教学决定，不代表它是最佳 PRM 底座；版本必须通过完整 commit SHA 固定。 |

## 标签与评估约定

- 本项目轨迹使用外部可审计的字段读取、版本选择、时间计算、规则引用和候选处理，不要求将隐藏 chain-of-thought 当作监督目标。
- 内部合同是 `+1=有证据支持且正确`、`-1=错误/无支持`、`0=当前合同无法裁定`；0 不进入二元分类训练但保留源轨迹。它刻意不同于 PRM800K 的中性/无进展标签。
- 过程前缀分类和整条轨迹 outcome 分类的样本数、输入长度和监督粒度不同；共享 base、数据 family、seed 和训练参数不构成完美因果隔离。报告必须给出各自样本/token 数。
- 步骤概率乘积与最低步骤分数分别作为项目候选聚合分数；乘积随步骤数增长会自然缩小，不自动等于经过校准的轨迹正确概率。首错定位、分组 top-1、平局、Brier/ECE 和外部规则检查要一并看。
- 小型规则任务可能被确定性 verifier 完整覆盖；若规则方法更准确且成本更低，不应只为引入神经模型而选 PRM。需要在新家族的人工审阅轨迹和独立下游评估中证明额外价值。

## 本地实现边界

`projects-25-vertical-post-training/customer-support-workflow/scripts/train_prm.py` 用 Transformers 的序列分类模型与 PEFT LoRA/full 模式训练二元 scorer。LoRA 配置明确把 `score` 放进 `modules_to_save`；生成器保持合成数据 pending，只有精确 hash 和 trajectory-ID 审核侧车通过，才允许构建 train/dev/holdout。当前这些只是源码和数据草稿；实际模型接口、训练数值、分类头保存/加载和目标容器资源均待用户运行核验。

## 2026-12-15：时间来源合同、future timestamp 与 family split

| 来源 | 核验内容 | 可支持的写作结论 | 适用边界 |
| --- | --- | --- | --- |
| Python 3.12, [`datetime` 文档](https://docs.python.org/3.12/library/datetime.html) | 区分 aware/naive datetime；aware 值包含时区关系，可通过 `astimezone()` 转到 UTC。`datetime.fromisoformat()` 接受时区偏移格式。 | v0.2 解析 ISO 时间后先规范到 UTC；缺偏移时不擅自假设当地时区，carrier 时间晚于决策时点时标为不一致而非负时长。 | 这是 Python 库的时间表示/运算接口，不判断哪个业务字段具有权威性；“carrier 字段权威、customer claim 未核验”只属于当前虚构样本合同。具体部署仍要确认生产数据时间源与时钟语义。 |
| scikit-learn, [`GroupShuffleSplit` API 文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) | `split(X, y, groups)` 使用传入的 group labels 生成索引切分。 | 同一 challenge family 的轨迹变体应固定到同一数据 split，避免共享模板家族穿越 train/dev/holdout。 | 文档不规定客服任务的正确分组字段，也不保证某个家族数足以估计泛化。本批为手工显式 family assignment，不是调用该 splitter 得到的随机样本。 |
| Kaufman, Rosset, Perlich & Stitelman, [“Leakage in Data Mining: Formulation, Detection, and Avoidance”](https://doi.org/10.1145/2020408.2020496) | 对数据泄漏的定义围绕建模目标，以及预测时哪些信息能够被合法使用；提供数据管理与 learn-predict separation 的方法视角。 | `last_update_at > as_of` 被设为时间顺序/可用性冲突挑战；未核验的客户口述时间不能自动替代系统字段，以免混淆证据可得性和来源身份。 | 论文一般性泄漏定义不证明本项目发生模型泄漏，也不验证合成的 carrier/customer 来源规则或其任何业务普适性。 |

### v0.2 项目派生合同与标签边界

新增 `synthetic-support-knowledge-v0.2.json` 与 `prm-scenarios.draft-v0.2.json`，只含虚构物流时间阈值和六种新挑战类型。案例 013 测承运时间晚于决策时点；014 测 as_of 有效但规则版本尚未开始；015 的权威/客户口述时间都留在同一处理桶；016 两者位于24小时阈值两侧；017 权威字段缺失但客户口述有时间；018 用 +02:00 与 Z 组合检查 UTC 归一。v0.2 仍包含原12家族，加六个新家族，总18；各家族轨迹不跨 split。

Python helper 对带偏移值调用 `datetime.fromisoformat()` 后转换到 UTC。缺任一时间、无偏移/解析失败或更新时间晚于 as_of 时，`elapsed_seconds` 为 null 并给“时间 unknown”候选处理；若时长可算但无任何有效策略版本，则给独立“版本 unknown”候选处理；多个版本同时有效按配置合同报错。生成的 customer-claim 错误轨迹用于形成 ORM 看不见/PRM 可见的同结果过程错例，也包括跨阈值导致 outcome 改变的对照。所有这类结构值、措辞和标签在人工逐例审核前都不具备训练资格。

当前锁定生成实例：76条轨迹、380步骤；287/93 是生成器给出的步骤正/负标签数量，48/28 是 outcome 正/负标签数量。数据仍 `pending_review`，不能视为人工标注结果或模型指标。hash、split 和运行边界登记在[第25册项目进度交接](../../progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md)。
