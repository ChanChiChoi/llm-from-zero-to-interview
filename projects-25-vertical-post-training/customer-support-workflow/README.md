# 全球公开自助客服项目

这是第二十五册的个人学习笔记与工程复现项目，不以出版、商用或牟利为目标。当前主产品面是面向全球公众的自助客服助手，模型直接回答消费者；公开访问是 threat model，不表示本项目已经接入真实用户或覆盖所有语言。模型不接真实订单/支付系统，不执行退款、改址等动作，也没有身份核验工具。当前范围见[项目合同 v0.2](project-charter-v0.2.md)与[公开消费者任务合同 v0.1](contracts/public-consumer-task-behavior-contract-v0.1.md)。v0.1 项目合同及既有坐席建议代码保留为隔离的历史/内部轨。

任务合同按轨道分别版本化。[公开消费者任务合同 v0.1](contracts/public-consumer-task-behavior-contract-v0.1.md)定义本册主产品的直接消费者回复；[五轨任务合同 v0.4](contracts/task-behavior-contract-v0.4.md)与[建议助手角色卡](contracts/role-card-v0.1.md)保留既有 ABCD/内部坐席 advice 轨，不作为公开回复目标。其他合同包括[合成偏好资料合同](contracts/persona-profile-contract-v0.1.md)和[安全行为政策草案](contracts/safety-behavior-policy-v0.1.md)。它们都是个人项目草案；角色、人设和安全条款尚未进入模型训练，也不是企业审批的客服政策。既有候选仍保留其创建时绑定的合同版本。

## 项目目标

公开消费者轨只读取当前会话和当前任务允许的版本化知识；不得让内部坐席注释、隐藏标签或其他用户资料进入公开上下文。ABCD raw action、固定版指引步骤、合成政策判断、内部坐席建议和消费者回复是不同目标，必须分开保存输入、标签和分数。项目仍按[后训练覆盖台账](../../progress/book-25-vertical-post-training/book-25-posttraining-practice-coverage-2026-12-08.md)逐项实践登记的方法。

ABCD 数据集适合作为复杂的启动样本，因为同一数据集包含多轮人际对话、客服流程指导和逐轮动作类标注，可以沿一条项目线观察上下文缺失、流程前置条件、值填充、长对话和错误级联等问题。它是特定在线零售场景下的数据，不等于任何企业的生产客服日志。

## 数据源与首轮审计

固定 source revision、主/辅助资产哈希、split 状态、test 使用边界和当前合成挑战准入情况汇总在[ABCD v1.1 项目数据 manifest](manifests/abcd-v1.1.json)。它只保存来源和审计元数据，不包含对话文本或数据副本；原始文件需在本地按固定 revision 获取并核对哈希。

- 官方仓库：<https://github.com/asappresearch/abcd>
- 固定版本 README：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md>
- 固定版本 ontology：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/projects-25-vertical-post-training/external/abcd/ontology.json>
- 论文：<https://aclanthology.org/2021.naacl-main.239/>
- 固定仓库 commit：**6b8700ce67c6b37b062dd7a60abc76d7ef832a97**
- 主数据文件：**data/abcd_v1.1.json.gz**
- 文件字节数：36,985,084
- SHA-256：**2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15**
- 解压 JSON：121,548,569 字节
- 本地快照不提交 Git；使用范围为个人学习和本地工程复现。

2026-12-03 对固定文件进行的首次结构审计得到：

| split | 对话数 | 轮数 | 平均轮数 | 最大轮数 |
| --- | ---: | ---: | ---: | ---: |
| train | 8,034 | 176,434 | 21.96 | 75 |
| dev | 1,004 | 22,380 | 22.29 | 65 |
| test | 1,004 | 22,169 | 22.08 | 56 |

本次还确认 train/dev/test 的 convo_id 两两无交集；每段对话包含 scenario、original 和 delexed。scenario 有 personal、order、product、flow、subflow 字段；其中 flow/subflow 是 gold 信息，不能未经可见性审查就拼入模型输入。delexed 的逐轮 targets 包含多种任务目标，retrieve_utterance 轮次带 100 个候选项。该统计来自固定压缩文件的本地解析，不是论文表格的抄录。

数据结构审计脚本位于 `scripts/audit_dataset.py`，可以用 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dataset.py --data data/abcd_v1.1.json.gz --ontology projects-25-vertical-post-training/external/abcd/ontology.json --output projects-25-vertical-post-training/customer-support-workflow/reports/dataset-audit.json` 重跑。审计报告不保存对话文本、场景值、target 值或文本哈希，摘要保存在 [`dataset-audit.json`](reports/dataset-audit.json)。

本地逐轮 target 审计显示，锁定 JSON 的 train/dev/test 中，`targets[1]` 的非空值只观察到 `retrieve_utterance` 与 `take_action`，null 数量与 customer 轮数一致：

| split | `retrieve_utterance` | `take_action` | null（customer 轮） |
| --- | ---: | ---: | ---: |
| train | 75,985 | 29,190 | 71,259 |
| dev | 9,600 | 3,684 | 9,096 |
| test | 9,544 | 3,608 | 9,017 |

固定版本的[官方 README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)和[ontology](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/projects-25-vertical-post-training/external/abcd/ontology.json)将 next-step 列为三种；固定版本的[官方 `utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)解释了两种口径的差别：CDS 预处理在读完每段对话后额外构造一个终止样本，将最后一轮 targets 复制后把 `targets[1]` 改成 `end_conversation`，并将回复排序目标 `targets[4]` 设为 `-1`。因此，原始 JSON 的逐轮统计看不到该类，但官方转换后的 CDS 样本包含它；按当前 10,042 段对话，该转换会新增 10,042 个终止样本。审计报告只统计原始文件，后续若复现 CDS，应另报转换后样本数并核对样本上下文与标签来源。

官方转换器给这个终止样本沿用最后一轮的 `turn_count`。本地审计中，train/dev/test 分别有 6,160/761/753 段对话以 agent 轮结束；这些终止样本会与对应的最后一条 agent 样本共享 `(convo_id, turn_count)`。[官方 `utils/evaluate.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/evaluate.py)按对话分组并依 `turn_count` 排序；我们自己的样本导出若把这两个字段当唯一主键，会发生碰撞。因此派生样本要增加 `sample_kind` 或单独 `sample_id`。这是数据管道键设计注意项，不代表官方评估实现有错。

固定 revision 的 CDS 预处理还会在每个原始 agent 轮之前的历史上建回复排序样本，在每个 action 轮之前的历史上建动作/值样本；当前 agent/action 文本是在样本构造后才追加。`verify-identity` 与 `validate-purchase` 各按三个值循环展开。按该固定源码逻辑估算，train/dev/test 的 CDS 样本数为 **122,969 / 15,512 / 15,368**；这是源码逻辑重建，不是官方预处理程序的本地运行。若使用 `(convo_id, turn_count)` 分组，会有 **11,222 / 1,389 / 1,384** 个重复键组。源码计算了带 `a/b/c` 的 `action_name`，但没有把它传入样本构造，因此官方 feature 没有显式保存位置。项目导出应生成独立 `sample_id`，另存样本类型和按循环顺序恢复的位置；口径见[审计报告](reports/dataset-audit.json)和[字段可见性合同](reports/field-visibility-contract.md)。

固定 revision 的 `--use-intent` 是 oracle-intent 消融：代码将当前目标意图拼进历史输入，默认关闭。启用后的结果只回答“已知正确意图时后续预测如何”，不能当作端到端结果。官方加载器把本体中的非枚举实体标记加入 tokenizer；值标签在枚举表中查找，或复制决策前上下文中的实体标记。官方 CDS 脚本选择 BERT，但加载器将 `bert-base-uncased` 写成未固定 revision 的名称，未声明原始运行使用的确切模型文件。本项目将值映射审计固定为 `google-bert/bert-base-uncased` revision `86b5e0934494bd15c9632b12f734a8a67f723594`、`transformers==4.48.3`、`tokenizers==0.21.4`；这是本地可复现配置，不声称恢复作者当时的 tokenizer 环境。

按固定 CDS mapper 对每个动作前缀进行 tokenizer 重放，统计得到：

| split | 候选值槽 | `value_label >= 0`（Value Accuracy 分母） | 候选槽映射为 `-1` |
| --- | ---: | ---: | ---: |
| train | 29,860 | 27,874 | 1,986 |
| dev | 3,747 | 3,501 | 246 |
| test | 3,744 | 3,488 | 256 |

该分母按官方 evaluator 的 `value_label >= 0` 定义，也与训练 `ignore_index=-1` 的有效值标签一致；它只表示 mapper 找到了枚举类别或上下文实体 token 位置，不证明值语义正确或符合政策。精确复放与本地配置见[动作值 tokenizer 审计](reports/action-value-tokenizer-audit.json)及 [`audit_action_values_with_tokenizer.py`](scripts/audit_action_values_with_tokenizer.py)。此前静态 triage 将 train 的 27,892 个槽判为“至少有一种映射线索”，tokenizer 重放后其中 18 个因精确映射条件未进入分母；dev/test 的这项计数恰好相同。三个 split 的 CDS 派生行数与结构审计中的 122,969/15,512/15,368 一致。test 数字仅为数据映射审计，不用于模型或阈值选择。

`next_step` 结构基线有两种分母。按原始 agent/action 事件一行一票，训练集多数类 `retrieve_utterance` 在 train/dev 为 **72.25% / 72.27%**，固定启发式“历史最后一位 speaker 是 agent 就预测 take_action，否则预测 retrieve_utterance”是 **66.27% / 66.43%**。按官方 CDS 转换将两种三值动作各扩成三行、但暂不计终止派生行，train/dev 多数类准确率变为 **66.11% / 66.17%**，同一 speaker 启发式变为 **61.36% / 61.55%**。角色规则读取原始 turn 的 speaker 元数据，而官方特征构造会移除 speaker 前缀，因此它是结构信号诊断，不是同输入模型对照。样本转换改变了类别权重；这些结果只针对 next-step 子任务，不是完整 CDS 得分。test 已用于结构审计、固定角色启发式及 action 文本/target 词元重合检查，没有据此选择模型或阈值；后续迭代只用 train/dev，不能称 test 为完全盲测。

### 首个可学习基线：固定决策前缀，比较角色输入

新增 [`build_decision_samples.py`](scripts/build_decision_samples.py) 按 raw agent/action 事件构造样本，一行对应一次决策；输入严格截到当前轮之前。它只导出 train/dev，并要求含对话文本的 gzip JSONL 写在仓库外。导出行数是 train 105,175、dev 13,284，与结构审计的 raw-event 口径一致。审计显示 agent 事件的目标恒为 `retrieve_utterance`、action 事件的目标恒为 `take_action`；当前 target-event speaker 本身不进入输入，所以该实验衡量“下一个记录事件是客服发言还是动作”。稳定 `sample_id` 可用于追踪错误；对话 ID 和特征正文只在临时样本文件中。

使用 scikit-learn 1.9.1 的 word-level TF-IDF（1-gram 和 2-gram，`min_df=2`，最多 200,000 特征）与 `LinearSVC(C=1.0)`，在 train 拟合并在 dev 比较：

| 方案 | dev accuracy | dev macro-F1 | `take_action` F1 |
| --- | ---: | ---: | ---: |
| train 多数类 | 72.27% | 0.4195 | 0.0000 |
| 历史文本，不含角色标记 | 78.35% | 0.7365 | 0.6252 |
| 历史文本，保留角色标记 | 79.67% | 0.7502 | 0.6423 |

显式角色标记这一次在 dev 上比纯文本高 1.32 个百分点 accuracy；这是一次固定配置比较，尚未做重复切分或显著性检验。role-tagged 方案在 dev 上把 8,160/9,600 个 `retrieve_utterance` 和 2,424/3,684 个 `take_action` 分对，分别有 1,440 和 1,260 个反向错分。结果说明历史文本含有可学习信号，也说明只看 accuracy 会遮住 `take_action` 的漏判；它不证明真实线上质量。

错误报告还按历史最后 speaker 和上下文长度切片。上下文长度四分位边界只用 train 计算，为 5、11、17 个历史轮次；role-tagged dev accuracy/macro-F1 分别为：1–5 轮 **88.28% / 0.8197**、6–11 轮 **77.34% / 0.7589**、12–17 轮 **74.89% / 0.7016**、18 轮及以上 **77.56% / 0.6990**。分数随切片变化但不是单调下降，后续需要检查具体错例和类别构成。空历史切片有 880 行且全是 `retrieve_utterance`，虽有 100% accuracy，却没有任何 `take_action` 正例；不应把它当作流程判断能力的证据。target-event speaker 与标签一一对应，只用于标注映射审计，不作为输入或模型表现分组。

该任务只覆盖原始事件中出现的两个标签。`end_conversation` 是官方 CDS 转换生成的额外终止样本，当前导出器没有包括；本轮没有评估终止决策、动作和值、规则/检索、大模型或 SFT。输入使用完整历史文本，不声称复现官方 tokenizer/截断。训练和 dev 的机器时间保存在[基线报告](reports/next-step-text-baseline.json)，只代表本地运行，不是服务延迟。test 曾用于早期固定规则诊断，候选方案只看 train/dev。

### 角色转移查表与错例复核

新增 [`baseline_speaker_transitions.py`](scripts/baseline_speaker_transitions.py) 作为纯结构诊断：只从历史 speaker 后缀建立 train 多数标签查表，未见状态向更短后缀回退，空历史退回 train 多数类。`K=1..8` 的 dev accuracy/macro-F1 依次为 `72.27/0.4195`、`72.27/0.4195`、`72.27/0.4195`、`72.55/0.4700`、`72.94/0.5244`、`73.19/0.5264`、`73.18/0.5338`、`73.10/0.5495`；训练状态从 3 个增加到 7,460 个。K=8 的 macro-F1 仍低于 role-tagged 文本基线的 0.7502。该查表不含文本、policy、scenario 或当前 target，不能被称为业务状态机。完整 per-class 指标与回退状态计数见 [`speaker-transition-baseline.json`](reports/speaker-transition-baseline.json)。

新增 [`sample_dev_errors.py`](scripts/sample_dev_errors.py) 从 role-tagged 错误中按两个方向与 train 轮数四分位交叉分层，每层固定抽 2 条，输出 ID/标签/元数据到仓库外；对话正文不会写入输出或 Git。16 条人工复核记录见 [`dev-error-review.md`](reports/dev-error-review.md)。抽样中两方向均出现“当前流程阶段需要指引/状态才能判断”的例子；这只是探索性观察，不估计错误原因比例，也没有业务专家判定标签质量。

因此 raw 两分类暂定为**数据管道和局部信号诊断**，不作为已冻结的客服流程建议任务。ABCD 的 next-step 还包含结束会话，动作选择又与 guidelines 和历史动作状态相关；进入客服建议模型选择或 SFT 前，需先冻结 policy-conditioned 输入/目标合同，确保端到端路径不读取 gold `scenario.flow/subflow`。固定版 guideline 和 KB 文件存放在 `/tmp`，没有提交数据副本。

项目环境使用锁定依赖：

```bash
uv sync --project projects-25-vertical-post-training --frozen
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py \
  --data data/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/baseline_next_step.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/next-step-text-baseline.json \
  --errors-output /tmp/book25-decision-samples/dev-predictions.jsonl
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/baseline_speaker_transitions.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/speaker-transition-baseline.json
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/sample_dev_errors.py \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --predictions /tmp/book25-decision-samples/dev-predictions.jsonl \
  --output /tmp/book25-decision-samples/error-review-sample.jsonl
```

train/dev/test 完整 delexed 对话没有精确重复，完整对话文本跨 split 交集为 0；original 与 delexed 的轮数和 speaker 顺序一致，但约 87% 的逐轮文本字符串不同。另有一轮仅覆盖 train→dev 最长决策前缀的词/字符近邻筛查，结果与限制见下文；它不等同语义近重复审计。

首轮字段合同已落在 [`field-visibility-contract.md`](reports/field-visibility-contract.md)：文本输入只含目标决策之前的 `delexed` 历史；`scenario.personal/order/product` 暂不输入；gold `scenario.flow/subflow` 和当前目标结果不进模型特征。固定版官方 CDS 会从历史文本移除 speaker 前缀；本项目显式比较是否保留角色标记。端到端子流程使用 `targets[0]` 监督并预测，指引目录通过固定 crosswalk 定位；下一步是把预测 intent 接入历史动作状态与 KB 序列，检验能否提出有依据的动作或安全回退。raw turn、CDS 派生行、训练可映射标签和评估分母分开报告。

### 子流程识别到指引定位：第一条可运行链路

数据审计确认，train/dev 的每段对话中 `targets[0]` 在所有原始轮次保持同一 55 类标签，且符合对应 `scenario.flow` 的 ontology 子流集合。`scenario.subflow` 则包含 96/94 种场景代码，部分带 `_how_1`、`_other_2` 等生成后缀，不能直接当作在线分类标签。分类输入仍只来自目标 agent/action 事件之前的 `delexed` 对话；`scenario.flow/subflow` 仅用于离线核验。

固定 ontology 的 55 个 intent 与固定 guidelines 的 55 个指引叶节点已写入 [`intent-guideline-map.json`](configs/intent-guideline-map.json)。交叉表显式记录每个映射，并通过 [`audit_policy_catalog.py`](scripts/audit_policy_catalog.py) 核验标签、所属 flow 和指引叶节点覆盖各一次。映射只解决“预测出哪个 intent 后去哪找指引”，不代表指引已经获得业务批准，也没有判断下一动作是否正确。结构核验结果见 [`policy-catalog-audit.json`](reports/policy-catalog-audit.json)。

这条基线只处理历史里至少出现过一条 customer 轮后的决策点：train 符合条件 98,000/105,175 行，dev 12,373/13,284 行。其余开场事件没有客户请求可供判断，因此不训练、不评分，也不强行按多数类推荐流程。`TF-IDF + LinearSVC` 在同一 train/dev 上的结果如下；top-3 是分类器前三候选对应的指引叶节点是否包含目标：

| 输入视图 | dev 决策点 top-1 accuracy / macro-F1 | top-3 intent accuracy | 每段对话首个有效决策 top-1 accuracy / macro-F1 | top-3 intent accuracy |
| --- | ---: | ---: | ---: | ---: |
| train 多数类 | 3.22% / 0.0011 | 3.22% | — | — |
| 历史文本 | 88.99% / 0.8640 | 95.29% | 77.19% / 0.7446 | 84.66% |
| 历史文本 + speaker 标记 | 88.94% / 0.8620 | 95.28% | 77.39% / 0.7486 | 84.46% |

决策点口径中，一段长对话会贡献更多行；因此同时给出每段对话第一个 customer-context 决策点的分数。角色标记的变化很小，单次 split 不足以判定哪种视图更好。dev 的主要混淆包括 `promo_code_invalid` 与 `promo_code_out_of_date`、`status_due_amount` 与 `status_due_date`、`out_of_stock_general` 与 `out_of_stock_one_item`。这些分类指标还没有测量错误路由后的动作成本、指引遵循或人工复核收益。

完整配置、各类分数、上下文长度切片和匿名预测 ID 见 [`subflow-guideline-baseline.json`](reports/subflow-guideline-baseline.json)；含对话前缀的样本和预测保留在 `/tmp/book25-decision-samples/`。复现命令：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_policy_catalog.py \
  --data data/abcd_v1.1.json.gz \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --guidelines projects-25-vertical-post-training/external/abcd/guidelines.json \
  --kb projects-25-vertical-post-training/external/abcd/kb.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/policy-catalog-audit.json

uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py \
  --data data/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples

uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/baseline_subflow_guideline.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/subflow-guideline-baseline.json \
  --errors-output /tmp/book25-decision-samples/subflow-dev-predictions.jsonl
```

这仍是“意图分类后定位指引”的轻量串联，不是完整 policy-conditioned 动作建议。下一节接上 KB 动作序列与历史动作状态，检查最简单的动作排序参照能覆盖到什么程度；gold 场景字段只用于单独标记的 oracle 上限。

### 固定 KB 列表：首个动作状态参照

固定 KB 中 55 个 intent 都有 action 列表；其中 30 种 action 名称与 train/dev 的动作标签完整吻合。我们先把每个数组当成严格有序列表，实现了一个参照规则：只有目标时点前的结构化 action 事件恰好构成列表前缀，才给出下一项；历史不匹配或走完整个列表就转人工。当前决策的 action 标签只用于离线评估，历史 action 输入是项目自定义合同，线上使用需要对应的可审计执行日志。

dev 的 action 决策共有 3,684 行。使用预测子流程时，列表前缀规则在其中 77.82% 能给出候选；给出候选时，动作标签 exact match 为 83.96%，占全部 gold action 行的 65.34%。再接入 role-tagged `next_step` 分类门后，输出候选的 exact-match precision 为 55.65%，对 gold action 的召回为 46.15%；“next-step 类型 + action 标签 exact match”是 72.33%。这些数字衡量与数据记录的匹配，不等同策略合规率。

复核固定版 `guidelines.json` 后发现，`credit_card`、`shopping_cart`、`search_results`、`slow_speed` 四个任务指令明确允许动作任意排序，但相应 KB 仍列出一个数组顺序。以 gold 子流程隔离顺序问题，在这四类的 283 个 dev action 行中，209 行满足简单的无序集合条件：目标动作在 KB 列表中、此前未执行，且历史动作均属于该列表并没有重复。对这 209 行，严格前缀规则有 59 行命中观测动作、87 行拒绝但目标仍可用、63 行输出另一项但目标也仍可用。另有 74 行涉及目标动作不在列表、历史动作不在该列表或重复动作，仍需核查。因而硬序列结果不能直接当作“错误策略”统计，也不能拿列表数组顺序作为所有流程的默认在线合同。逐项口径和匿名样本 ID 见[动作顺序复核](reports/kb-action-order-review.md)及[动作顺序诊断报告](reports/action-order-mode-audit.json)；配置保存在 [`action-order-modes.json`](configs/action-order-modes.json)。

这里的 `guidelines.json` 是公开数据集任务指引，不是本项目获批的生产策略。现已逐项扫过全部 55 个 intent：4 个任务指令明确允许动作任意排序；其余 51 个保留为顺序语义未冻结。它们大多含局部顺序词或条件说明，但这些文字可能只描述字段收集、单个按钮操作或一个分支，不能自动还原成全局线性序列。详细记录见[`KB 动作顺序复核`](reports/kb-action-order-review.md)和[全 intent 审计](reports/intent-action-contract-audit.json)。

全量目录对照还有几项合同缺口：55 个 intent 中，53 个直接按钮集合与对应 KB 集合相同；另外两个 KB 动作只在嵌套/条件说明中被引用。还有两个叶节点引用了当前菜单与 KB 之外的跨流程动作。指引 action type 与 ontology 类型有 6 个实例不一致。这些字段需分层保留，不能压成单一无条件白名单。

现已生成[来源可追踪动作复核矩阵](reports/action-state-review-matrix.json)：它逐条登记直接动作节点和指引中的方括号动作引用，并保留来源 JSON 路径；引用边只表示“指引提到了该动作”，不自动成为前置条件、状态转移或可重试规则。10 条高价值候选关系已进入[动作状态边审核登记表](reports/action-state-edge-review-register.json)，逐条标注来源路径、关系类型、待核问题和审核状态；目前全部为 `pending_business_review`，没有任何一条可执行。另一个 dev-only [值字段、终止与重复事件审计](reports/action-value-terminal-repeat-audit.json)检查了 3,684 条 action event，其中 2,523 条关联本体声明的 value fields，得到 3,747 个按固定 CDS 代码形态展开的候选值槽。原始轮次没有 `end_conversation` target，固定 CDS 每段对话派生一个终止样本；dev 中有 137 次“同一对话内动作标签再次出现”的后续事件，涉及 95 段对话，其中 22 次是相邻 action turn。它们不能直接解释成重试，更不能据此判断幂等性。tokenizer 下的精确标签分母见[动作值 tokenizer 审计](reports/action-value-tokenizer-audit.json)。

dev 的 3,684 条 gold action 决策中，462 条目标不在当前 intent KB 集合，534 行历史含集合外 action；这些历史动作在后续决策前缀中累计出现 915 次，同一条 raw action turn 可能被多个前缀重复计入。另有 167 行历史有重复动作、137 行目标已在历史出现；至少命中一类的行有 903 条。去除这些范围/重复例外后，2,781 行满足简单集合条件；其中 2,411 行与 KB 数组下一项 exact match（86.70%）。这是固定列表对原始记录的诊断，不是策略合规率；其余模式差异不能自动归为错标签。预测意图串联的 strict-prefix 指标仍见[`kb-action-sequence-baseline.json`](reports/kb-action-sequence-baseline.json)，匿名逐行台账留在 `/tmp/book25-decision-samples/kb-action-dev-review.jsonl`。

菜单外目标较多的 `pricing`、`policy`、`manage`、`status_shipping_question`、`reset_2fa` 五类合计 142/462 行。固定版指引与样本记录的几个对照显示，跨菜单目标会涉及身份验证、FAQ 分类、账户/订单更新和相邻子流程动作；成因还不能从数据集现有标签中裁定。代表样本的稳定 ID、前序动作标签、源菜单和复核问题见[高发菜单外动作分诊](reports/action-event-scope-triage.md)。`intent-action-contract-audit.json` 另按 intent/action 汇总目标标签，并注明历史动作的前缀重复计数口径。

### 条件式 raw action 名称基线

动作来源扫描后，先将“复现下一条记录动作”和“推荐当前指引菜单内的客服操作”拆开。菜单建议还缺逐 intent 的已审状态边、重试/幂等和终止规则，所以先测一个较窄的问题：在样本已知属于 customer-context `take_action` 行的条件下，根据目标事件之前的历史预测全局 30 类 action 名称。`gold_next_step=take_action` 只参与离线筛选，不是推理时可用的输入；这个模型不能单独决定应不应该执行动作，也没有菜单掩码、动作值或 gold subflow 输入。

训练集有 29,186 行，dev 有 3,684 行。多数类 `pull-up-account` 在 dev 上 accuracy 为 19.22%、macro-F1 为 0.0107。word-level TF-IDF + `LinearSVC` 在相同数据合同下得到：

| 输入视图 | dev accuracy | macro-F1 | weighted-F1 |
| --- | ---: | ---: | ---: |
| 历史文本，不含角色标记 | 83.31% | 0.8019 | 0.8316 |
| 历史文本，保留角色标记 | 83.33% | 0.8030 | 0.8316 |

角色标记的 accuracy 只高 0.027 个百分点；这是一份固定 dev split 上的差异，没有重复切分或显著性检验，不能据此认定加入角色一定有收益。高频错分包括 `verify-identity → pull-up-account`（24 行）、`search-pricing → select-faq`（16 行）、`try-again ↔ log-out-in`（各 13 行）。少量匿名样本复核还看到：动作处于相邻流程阶段、先前动作与下一动作不能混为一项，以及某些事件超出当前 intent 的直接菜单。错分复盘见[动作事件错例记录](reports/action-event-error-review.md)；原文保留在本地临时数据中，不写入仓库。

运行使用 Python 3.12.9、NumPy 2.5.5、scikit-learn 1.9.1；TF-IDF 仅在 train 拟合词表和 IDF，dev 只做 transform/score。本地单次运行中，角色标记视图的向量化拟合/分类器拟合/dev 3,684 行批处理耗时分别为 5.844/8.310/0.822 秒；纯文本视图为 5.539/7.871/0.725 秒。没有记录峰值内存、CPU 型号和线上请求延迟，因此这些数字只描述本地批量复现。配置、输入 hash、每类指标和完整错分矩阵在[基线报告](reports/action-event-baseline.json)。

复现命令：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/baseline_action_event.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/action-event-baseline.json \
  --errors-output /tmp/book25-decision-samples/action-event-predictions.jsonl
```

本轮不使用 test；但项目更早的结构与固定启发式诊断曾读取 test，故不能称其为完全盲测。83.33% 只表示在 gold action 行中复现记录标签的比例。它不评价菜单合法率、顺序/前置条件、动作值、next-step 与动作串联或整段任务成功；不能作为客服建议质量或 SFT 立项依据。

### 集合外动作复核：先分清事件预测与建议选择

第二轮仍用 gold intent 隔离四个显式无序 flow。将 `guidelines.json` 的按钮名映射为 action label 后，四个指引动作集合都与各自 KB 成员完全一致。此前 74 个未解决样本按互斥优先级拆为：34 个 gold action 不在当前子流程菜单/KB，35 行历史含集合外动作，3 个 gold action 已出现，2 行历史有重复 action。独立标志会重叠：49 行历史曾包含集合外动作，其中集合外历史标签在后续决策前缀中累计出现 73 次；同一 raw action turn 可能重复计入。四类标志的并集仍为 74 行。

34 个集合外目标涉及 10 个标签，全部存在于全局 ontology，且在其他 intent 的 KB 中出现。固定 ontology 把动作分为 `kb_query`、`interaction`、`faq_policy`。例如 `pull-up-account` 是常见的其他流程动作，`search-faq`/`search-pricing` 是 FAQ/检索类事件，`record-reason` 是带值的交互事件。原始 event 流因此不能直接等同于客服面前的当前子流程动作菜单。更进一步的 283 行统计、动作类型、交叉出现次数和匿名 ID 见[集合例外审计](reports/action-set-exception-audit.json)与[复核记录](reports/kb-action-order-review.md)。

在训练或选择规则之前要决定预测对象：复现下一条 raw action event，或从当前已核验的指引菜单推荐一个客服操作。前者保留全局事件类别和事件历史；后者要把菜单外准备/检索事件作为单独事件层或显式未决标签处理。重复 action 也需按动作核对重试语义和副作用，不可统一去重或默认可重复。两条路线都不等于策略合规率。

复现 strict-prefix 参照：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/baseline_kb_action_sequence.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --next-step-predictions /tmp/book25-decision-samples/dev-predictions.jsonl \
  --intent-predictions /tmp/book25-decision-samples/subflow-dev-predictions.jsonl \
  --kb projects-25-vertical-post-training/external/abcd/kb.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/kb-action-sequence-baseline.json \
  --errors-output /tmp/book25-decision-samples/kb-action-dev-review.jsonl
```

复现无序流程的局部集合诊断：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_order_modes.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines projects-25-vertical-post-training/external/abcd/guidelines.json \
  --kb projects-25-vertical-post-training/external/abcd/kb.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects-25-vertical-post-training/customer-support-workflow/configs/action-order-modes.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/action-order-mode-audit.json
```

该诊断使用 gold 子流程作为 oracle，只检查动作是否仍在剩余集合中；它不选择或排序下一动作，也不构成端到端结果。

复现集合例外与动作范围复核：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_set_exceptions.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines projects-25-vertical-post-training/external/abcd/guidelines.json \
  --kb projects-25-vertical-post-training/external/abcd/kb.json \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects-25-vertical-post-training/customer-support-workflow/configs/action-order-modes.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/action-set-exception-audit.json
```

复现全部 55 个 intent 的动作菜单、顺序语言和 dev 事件范围审计：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_intent_action_contracts.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines projects-25-vertical-post-training/external/abcd/guidelines.json \
  --kb projects-25-vertical-post-training/external/abcd/kb.json \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --mapping projects-25-vertical-post-training/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects-25-vertical-post-training/customer-support-workflow/configs/action-order-modes.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/intent-action-contract-audit.json \
  --review-matrix projects-25-vertical-post-training/customer-support-workflow/reports/action-state-review-matrix.json
```

该脚本仅读 dev 的 customer-context gold `take_action` 行；gold intent 只用于隔离每个动作集合的 oracle 诊断。序列 marker 仅作来源文本线索统计，不自动判定固定顺序或条件流程；test 不读取，报告不存对话正文。

复现 dev 值映射、终止与重复事件诊断：

```bash
uv run --project projects-25-vertical-post-training --frozen python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_values_and_states.py \
  --data data/abcd_v1.1.json.gz \
  --dataset-audit projects-25-vertical-post-training/customer-support-workflow/reports/dataset-audit.json \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --output projects-25-vertical-post-training/customer-support-workflow/reports/action-value-terminal-repeat-audit.json
```

该脚本只对 dev 行计数，不输出原始值或文本；它的 ontology/原始标记统计是候选路径 triage。终止样本数按固定 CDS 源码推导，重复事件不解释为可重试或幂等。

精确复放固定 CDS value mapper（需要已缓存的 `transformers` / `tokenizers` 包和固定 BERT 词表）：

```bash
curl --fail --location --silent --show-error --output /tmp/book25-bert-vocab-86b5.txt \
  https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt
uv run --no-project --python 3.12 --with transformers==4.48.3 --with tokenizers==0.21.4 \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_values_with_tokenizer.py \
  --data data/abcd_v1.1.json.gz \
  --dataset-audit projects-25-vertical-post-training/customer-support-workflow/reports/dataset-audit.json \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --vocab /tmp/book25-bert-vocab-86b5.txt \
  --output projects-25-vertical-post-training/customer-support-workflow/reports/action-value-tokenizer-audit.json
```

## 使用条件与数据处理边界

项目按个人学习笔记和工程复现推进，不计划出版、商用或牟利。官方仓库包含 MIT LICENSE，但 README 未明确该声明对每个数据资产的覆盖范围；在项目记录中保留该许可来源和数据使用限制，不把这项核验当作当前选题的阻断。原始数据副本保存在仓库的 data/abcd_v1.1.json.gz 供本书复现与读者核对，不作为原始发布方授权依据。

数据集论文描述的是人参与的在线零售客服场景；仓库将 scenario 中的个人、订单和产品信息描述为虚构信息。不能把真人参与的对话写成企业生产日志，也不能把虚构身份字段表述为真实企业数据脱敏验证。

## 小模型加载与资源探针

第五章准备了独立的首次推理环境，不会读取 ABCD 对话。脚本固定候选模型 revision，用一条合成客服提示检查容器中的权重加载、模板生成和显存报告；它不验证任务质量或训练能力。

探针代码：[probe_model_runtime.py](scripts/probe_model_runtime.py)；依赖文件：[requirements-model-probe.txt](requirements-model-probe.txt)。模型角色分开记录：Qwen/Qwen2.5-1.5B Base 是 DAPT/raw-action SFT/PEFT 的主训练链起点；Qwen/Qwen2.5-0.5B-Instruct 是 RAG 与自然语言 response-SFT 的辅助分支；Qwen/Qwen2.5-3B-Instruct 是已后训练的对照。它们不能因同属 Qwen2.5 就当作同起点对比。V100 用户可参照 PyTorch 官方 PyTorch 2.10.0 + cu128 安装组合：

~~~bash
python3.12 -m venv .venv-book25-runtime
source .venv-book25-runtime/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-model-probe.txt
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
mkdir -p projects-25-vertical-post-training/customer-support-workflow/reports/model-runtime-probe
python projects-25-vertical-post-training/customer-support-workflow/scripts/probe_model_runtime.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --output projects-25-vertical-post-training/customer-support-workflow/reports/model-runtime-probe/qwen25-3b-instruct.json
~~~

RAG/response-SFT 使用的 0.5B-Instruct 辅助分支也可单独探查：

~~~bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/probe_model_runtime.py --model Qwen/Qwen2.5-0.5B-Instruct --output projects-25-vertical-post-training/customer-support-workflow/reports/model-runtime-probe/qwen25-0.5b-instruct.json
~~~

该模型已加入探针固定 revision 列表。短生成报告只验证容器的模型加载与模板路径，不证明其 response-SFT、偏好优化或 RAG 回答质量；目标容器运行仍待回传。

在容器内先检查显卡空闲情况，再调整 CUDA_VISIBLE_DEVICES。不要把宿主机卡数、模型权重文件大小或一次成功加载推断成全参数微调、LoRA、量化、PPO 或 GRPO 已可运行。后续每类方法会按实际需要单独锁依赖并记录训练峰值；探针结果回传后再确定第一条训练路线。

## Raw action event 的 SFT 数据转换

第六章新增 prepare_sft_raw_event.py，从已导出的固定版 train/dev agent/action 决策前缀中筛选真实 action event 目标，再转换为 conversational prompt/completion JSONL，并生成不含对话正文的 lineage sidecar。completion 只预测源记录的 action name；`gold_next_step=take_action` 只用于离线筛选。这个实验目标是复现 ABCD 中记录的下一条 action event，不是获批的客服菜单建议。脚本要求输入 manifest 的 ABCD commit/hash、文件哈希与 split 行数符合固定版本，故意不导出 test，并拒绝把含对话正文的输入/输出目录放在仓库内。

任务定义以“下一条记录属于 action event”为已知条件：转换器不训练 event type 分类，也不判断是否应该触发该动作或其业务合规性。

在拥有固定版数据文件的机器上运行：

~~~bash
uv run --project projects-25-vertical-post-training --frozen \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py \
  --data data/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples-20261218-v2

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_raw_event.py \
  --input-dir /tmp/book25-decision-samples-20261218-v2 \
  --output-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4
~~~

本机在 Python 3.12.9 下直接运行了数据导出和转换脚本；`uv run` 包装本身尚未单独核验。前缀导出实际产出 train 105,175 行、dev 13,284 行。初版 raw-action SFT v0.3 保留全部 action 行（29,190/3,684）；输入审计发现 train 有 3 条完全相同的空历史提示却对应三个不同动作标签，另有 1 条无客户历史的 agent-only 输入。线性基线资格条件要求至少一轮先前客户发言，因此当前 SFT 版本 v0.4 采用相同条件，排除 train 的 4 行并保留全部 dev，最终为 29,186/3,684。原 v0.3 数据保存在 `/tmp/book25-training-signals/raw-action-event-sft-v0`，审计报告保存在 `/tmp/book25-training-signals/raw-action-event-sft-v0-audit.json`；用于保留问题证据，当前训练链使用 v0.4。

数据转换 manifest 绑定输入/输出哈希、源行数、筛选行数和 target mode；lineage sidecar 保存 sample ID、源对话、目标轮、此前上下文轮数、此前客户轮数、最近发言角色及输入导出文件哈希。运行无文本泄漏的精确提示审计：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_sft_raw_action_inputs.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --source-export-dir /tmp/book25-decision-samples-20261218-v2 \
  --report /tmp/book25-training-signals/raw-action-event-sft-v0.4-input-audit-v0.2.json
~~~

v0.4 的 train/dev 都没有“同一提示映射多个动作标签”的冲突组；train 还保留一组三条同提示同标签的重复。审计逐行核对源导出与 SFT 的 sample ID、动作标签及顺序，train/dev 全部精确匹配基线资格筛选结果；train/dev sample ID 与对话 ID 均无交集。审计只写哈希、标签、sample ID 和上下文计数，不导出对话文本。训练、模型预检与目标容器环境尚未运行。

如需从同一固定源重新复现 v0.3 的全 action 行输入问题，可单独生成 audit-only 数据目录；`--include-no-customer-context` 只用于复现审计，SFT/PEFT/Verifier/GRPO loader 会拒绝该行选择合同：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_raw_event.py \
  --input-dir /tmp/book25-decision-samples-20261218-v2 \
  --output-dir /tmp/book25-training-signals/raw-action-event-sft-v0.3-audit \
  --include-no-customer-context

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_sft_raw_action_inputs.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-sft-v0.3-audit \
  --source-export-dir /tmp/book25-decision-samples-20261218-v2 \
  --report /tmp/book25-training-signals/raw-action-event-sft-v0.3-audit-input-audit-v0.2.json
~~~

### 全参数 SFT 训练与任务评估

训练脚本：[train_sft_raw_event.py](scripts/train_sft_raw_event.py)；锁定依赖：[requirements-sft.txt](requirements-sft.txt)。当前 V100 候选用 PyTorch 2.10.0 + cu128；PyTorch 官方历史版本页列出对应安装方式，2.11 发行说明称 cu128/cu129 预编译包已不含 Volta 支持，因此不要安装未固定的最新版。[历史版本安装页](https://pytorch.org/get-started/previous-versions/)；[2.11 发行说明](https://github.com/pytorch/pytorch/releases/tag/v2.11.0)。如果目标环境尚无经过核验的 V100 兼容 PyTorch，在激活目标虚拟环境后使用同一 `python3` 安装 CUDA wheel 与项目依赖：

~~~bash
python3 -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-preflight \
  --loss-scope assistant_only \
  --max-seq-length 512 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-sft-assistant-only-preflight.json
~~~

该报告路径只供一次成功的预检使用。若更换 GPU、依赖或预检参数后复跑，请改用新文件名（例如 `/tmp/book25-sft-assistant-only-preflight-attempt-2.json`）；脚本保留旧报告，不会覆盖它。预检 JSON 会记录带 UTC 时间戳的 GPU memory snapshot，列出每张进程可见卡的全局空闲显存和总显存（见 [PyTorch 2.10 API 文档](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html)）。这个值只代表采样时刻，不会预留设备资源；开始训练前仍要重新检查目标容器内的 `nvidia-smi`，再运行正式命令。DAPT、raw-action 全参数 SFT、PEFT、response-SFT 与 DPO runner 捕获 `torch.cuda.OutOfMemoryError` 后，会尝试在对应输出目录新增唯一的 `cuda-oom-failure-<UTC时间>-<PID>.json`，记录失败阶段、参数、已收集的数据/模型摘要、PyTorch allocator 当前计数与报告峰值、可用时的 inactive split/分配重试等 `memory_stats` 项、GPU 全局显存快照，以及实际入口脚本和[共享 OOM helper](scripts/cuda_oom_reporting.py) 的 SHA-256；某些诊断项在 CUDA 错误后可能不可用。脚本随后重新抛出原异常，因此终端仍有完整 traceback 且进程非零退出。该 side report 不能替代完整 stdout/stderr、preflight JSON 和失败前后的 `nvidia-smi` 输出，也不把异常以外的 CUDA/驱动故障伪装为 OOM。

先在同一批稳定 dev 子集上测 Base 模型，再启动一条全参数 assistant-only SFT。第一次训练使用 200 个 optimizer steps，报告只代表这次短跑；若要比较 full-sequence 与 assistant-only 目标，应按同一配置各训练一条独立分支，再对两条 checkpoint 运行完整 dev 生成评估。两种 loss scope 的有效 token 数不同，不能把平均 dev loss 当成横向优劣读数；第九章给出 full-dev 命令和显式比较方式：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-base-dev-256 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --precision fp16 \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 256

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256
~~~

训练器检查所有模型参数均可更新，并生成 dev loss、assistant JSON 有效率、动作名 exact match、macro-F1、峰值显存和软件/设备报告。`dev-action-predictions.jsonl` 仅保留 sample ID、行号、gold/predicted action name 与匹配标志；另输出无 gold 的 `verifier-predictions.jsonl`，每行只含 sample ID 与原始模型 completion，供第十九章统一 verifier 复核。两类预测、数据、checkpoint 和报告均在仓库外。可对最终 checkpoint 再跑完整 dev（`--eval-only --eval-limit 0`）并与 Base 对照。该脚本和训练命令还没有在目标容器实跑，不能把预期指标写成实验结果；ABCD 标签也只代表 benchmark 记录，不等于已批准的客服动作。

要让比较器允许这两种 loss scope，只在确认两条训练使用相同训练样本选择、步数、batch/累积、学习率、seed、精度、代码/依赖和 CUDA 评估环境后，显式加 `--allow-loss-scope-difference`。它显示实际训练样本数、各自的 loss scope 与 eval 监督 token 数，只比较完整 dev 的生成任务指标；命令和边界见[第九章 SFT 实操](../../progress/book-25-vertical-post-training/old_09-监督微调SFT.md)。

第九章还安排同协议下的全参数 AdamW/GaLore 实操。`requirements-sft.txt` 固定 `galore-torch==1.0`；训练报告额外记录优化器 treatment、匹配的 `Linear` 模块、optimizer-state tensor storage、峰值 allocated/reserved、样本吞吐和训练时间。比较器的 `--allow-optimizer-difference` 仅放行 optimizer/其参数/目标模块/版本不同且其余训练合同完全一致的 AdamW 与 GaLore 报告。它不把优化器状态大小等同于总显存，也不把论文节省比例当成本项目结果。新增依赖会改变 requirements hash，因此必须用当前 runner 重跑对应 AdamW 基线，再与 GaLore 做完整 dev 对照；命令见[第九章 GaLore 小节](../../progress/book-25-vertical-post-training/old_09-监督微调SFT.md)。目前代码、依赖和文档已静态交付，目标容器兼容性与训练结果待运行。

### 偏好/PPO 对齐用的自然语言 response SFT

raw-action 分支输出动作名 JSON，不是偏好模型和 PPO 的自然语言 policy。当前 `challenge-drafts/knowledge-persona-samples.draft-v0.4.json` 中有 24 条 assistant-response 合成挑战，覆盖 12 个 family；candidate behavior 全部待审，不能直接作为 label。v0.1–v0.3 保留为历史批次。先在仓库外制作审核包，reviewer 需重写 `approved_target`，审核项目角色/安全/偏好资料合同并单独打开个人学习准入；每个 family 只能进入 train、dev、holdout 或 exclude 之一。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py review-packet \
  --output-dir /tmp/book25-response-sft-review-20261218-v8

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py export \
  --review-file /tmp/book25-response-sft-private/review-decisions.jsonl \
  --output-dir /tmp/book25-response-sft-v4
```

当前审核包格式为 v0.4，审核说明为 v0.3。它在仓库外输出 `review-instructions.md`、逐条绑定来源与上下文的 packet/template、只读 `review-context/` 合同和合成知识/偏好资料副本，以及记录文件 hash 的 manifest。审核者要核对偏好资料的 consent、scope、有效期和模型可见性，重写 `approved_target`，并将同一 `challenge_family_id` 的近邻分到同一 split。031–032 的 profile 状态由 `profile_ref` 和查找时点经 canonical resolver 生成；manifest 绑定 resolver、profile store 和派生快照，导出时重新解析并拒绝来源或内容不一致的回执。此前 v7 包绑定旧样本、说明和生成器 hash，不能用于当前导出；源样本、合同、知识或生成器变化后，须重新生成并复审。导出器要求 train/dev/holdout 都有已审核样本，并检查 source hash、family 隔离和 reviewer provenance；当前准入门关闭，因此尚不能导出训练集。`train_sft_behavioral_response.py` 使用固定 Qwen2.5-0.5B-Instruct revision，支持 `--method full` 和 `--method lora`。它验证 prompt/full token 前缀和序列长度；run report 记录 tokenizer fingerprint、训练样本选择、优化协议、代码/依赖 hash、目标 Python 进程的设备信息、模型工件 hash 与 dev 预测 hash。训练命令显式要求 FP16。它生成自然语言预测供人工 rubric 复核，不把 token loss 当行为通过率。LoRA adapter 可在目标模式、底座 revision 与 run report 匹配后作为第十四章 PPO、RLOO 或 REINFORCE++ 两变体的 policy adapter 输入。完整命令见[第九章](../../progress/book-25-vertical-post-training/old_09-监督微调SFT.md)和[第十章](../../progress/book-25-vertical-post-training/old_10-参数高效微调LoRA-QLoRA-IA3.md)；这条支线尚未审批或在目标容器运行。

第十章的 response full-vs-LoRA 对照使用 `scripts/compare_behavioral_sft_runs.py packet` 核验同一已审核数据/训练合同，再为同题生成随机 A/B 顺序的 dev 盲包。至少两位 reviewer 分别为候选评分并记录偏好后，用 `audit` 汇总 paired 分差、关键失败、family 切片与分歧。此工具不读取 holdout，不自动选型；脚本和成对 rubric 见[第十/十一章工作稿](../../progress/book-25-vertical-post-training/old_10-参数高效微调LoRA-QLoRA-IA3.md)与[第十一章工作稿](../../progress/book-25-vertical-post-training/old_11-SFT评估与错误归因.md)。

## 项目阶段与决策门

### 两种数据扩展路线

- **问题先行**：针对意图歧义、长上下文、缺字段、用户改口、流程冲突和范围外请求等攻关点，先设计并审核挑战样本，再用实验比较合适的处理方法。
- **知识先行**：先加入有版本的垂域知识或角色/个人人设信息，例如会员/用户画像、商品或服务条款、领域术语和偏好，再设计符合客服场景的样本检查模型是否会正确使用。

每条新增样本都标记原始/人工构造/合成来源、设计目的、父样本或知识版本、生成方式、标签依据和审核状态。原始 split、训练增强集和独立挑战评估集分开报告；用于训练的扩展样本不能同时充当挑战测试。test 已用于固定启发式诊断，不参与后续迭代选型。新增样本是人为构造的工程练习，不能被描述为真实客户流量分布。

已根据用户名找回与订阅续费两组 train/dev 近邻候选建立四条 v0.1 初始[合成挑战样本草案](challenge-drafts/README.md)，并新增五条 v0.2 身份核验时间/账户边界样本；001–009 共九条，仍全为待审且不可训练、不可评估。候选 ID 仅是设计灵感，不是确认的父样本关系；草案没有复制原对话，也没有金标。原样本 002 缺少核验事件 ID、时间戳和账户绑定，只能测试元数据不足；新增样本才覆盖 899/900/901 秒、账户不匹配和时间戳缺失。15 分钟是本项目的合成实验变量，不是 ABCD 规则或行业标准。详情见[审核登记表](challenge-drafts/review-register.md)、[政策轨道评估草案](challenge-drafts/policy-track-assessment.md)与[决策记录契约](challenge-drafts/decision-record-contract.md)。

第七章批次的 v0.1–v0.3 均保留为历史文件；当前 v0.4 扩展版有 010–038 共 29 条、13 个 family，存于[知识与人设样本包](challenge-drafts/knowledge-persona-samples.draft-v0.4.json)。它们覆盖版本化知识、偏好资料同意与作用域、客户陈述/合成状态来源、后续改口、动作权限、身份/隐私和帮助性邻居。行为响应子集 015–038 为 24 条、12 个 family；031–032 通过版本化 profile 引用、查找时点和 resolver 得到模型可见状态，全部样本仍待审。具体来源、family 与分支状态见该文件和第七章记录。另有独立的[第24章人设一致性批次](challenge-drafts/persona-consistency-samples.draft-v0.1.json)，以及独立的[安全 SFT 挑战批次](challenge-drafts/safety-alignment-samples.draft-v0.1.json)。这些都是分版本的手工合成数据，不是真实流量；各批审核与训练/评估资格仍关闭，没有新模型评测结果。

#### Self-Instruct / Evol-Instruct 种子扩充

新增 [7 条模型生成种子草案](challenge-drafts/instruction-generation-seeds.synthetic.draft-v0.1.jsonl)和 [`generate_instruction_candidates.py`](scripts/generate_instruction_candidates.py)，覆盖第七章现有七个挑战 family。种子都为人工合成，但目前仍是 `pending_review`，尚未批准生成；脚本仅接受逐条审核并明确授权的 seed，使用固定 Qwen2.5-3B-Instruct revision，支持 Self-Instruct 风格的新任务扩展和 Evol-Instruct 风格的单操作改写。生成结果、manifest 与逐条审核模板写到仓库外；脚本只做 JSON/schema 和批内完全重复检查，不判断政策、语义、答案正确性或近重复。生成答案永远是未验证建议，训练和评估资格保持关闭。安装环境复用 `requirements-sft.txt` 中的 Transformers/Accelerate 版本，PyTorch 按目标 CUDA 环境单独安装；命令示例见[第七章正文](../../progress/book-25-vertical-post-training/old_07-难例垂域知识与人设样本.md)。

本轮将参考记录按目标拆成 raw action event、固定脚本和合成政策轨三类：[`raw action event 契约`](challenge-drafts/raw-action-event-reference-contract.md)只接受固定源里的 action 目标轮；[`字段来源与 lineage 审计`](challenge-drafts/challenge-field-lineage-audit.md)回查发现，四个近邻候选 ID 全是 agent 回复行（`retrieve_utterance`，action 标签为空），不能用作 raw action reference。候选文件现有 17 条记录：002、005–009 的两条身份轨共 12 条，001 的固定身份因子约束、003 的两种金额处理、004 的固定 `$99` 脚本及合成账单冲突处理共 5 条。它们仍待审、所有资格门关闭；固定脚本的输出不外推为生产政策。审计还区分了 002 整组结构化核验字段缺失与 009 显式 `verified_at: null`；001/004 的 `synthetic` 来源标记只补 provenance 元数据，本轮新增候选 reference 未改动原挑战文本或把候选升级为金标。

### 企业式复杂度模拟维度

ABCD 这个公开基准提供固定 schema、数据切分和预设标注；企业系统还可能遇到字段漂移、历史记录不齐、标签口径分歧、规则版本并存和反馈链条不完整等问题。后续可在不改写原始 split 的前提下，为项目加入受控模拟层：同一业务字段的多种写法或缺失、标签边界重叠/标注分歧、流程/政策版本更新、长尾动作序列、跨多轮才出现的条件、用户改口、上下文截断、人工修正与流程外请求。每种变化都单独开版本并设定想回答的问题；先看它是否引入目标失败，再比较处理方案。模拟层用于建立攻关案例，不声称复现了某家企业的数据分布。

1. **数据门**：固定来源与哈希，理解字段、标签和切分；发现泄漏、缺失或不可用字段时先收缩任务。
2. **首轮基线门**：比较规则/状态机、检索和适合主任务的轻量模型，按实际错误决定后续路线。
3. **实操覆盖门**：覆盖台账中的每种后训练方法都要实际准备相应信号并运行一个可控分支；现有数据太简单时，先构造并审核能暴露目标缺口的样本。分支结果可以淘汰、不进入后续 checkpoint，但不能因当前基线较好或某种样本暂缺而跳过该方法。
4. **难例门**：从验证错误与人工审阅中建立独立挑战集，再公平比较补标、指引修订、检索、合成样本和训练方案。后续不以 test 反复选型；由于 test 已有固定启发式诊断，若需要完全盲的最终评估，应另建带来源与审核记录的挑战留出集。
5. **服务门**：输出经过 schema 与流程规则校验，交人工确认；不触发真实业务副作用。

每个门之后都重看后续大纲和目录。总纲、读者目录、章内目录和章节数量都是当前工作地图；随着数据问题、方法结果、人工审核与目标环境运行证据，可以重排、拆并、增删章节，不把现有标题和章数当作冻结标准。详细修改触发条件、决定和章节影响写入仓库 progress/，外部数据集事实与来源写入 research/。

支持 `--preflight-only` 的训练 runner 可能把自己的 `preflight-report.json` 写在 `--output-dir` 中。正式运行可复用该目录的条件是：目录里只有这份由同一 runner 生成的普通文件预检报告（不接受符号链接）；runner 会重新执行本次校验并更新报告。若目录里有 checkpoint 或其他文件，仍须指定新的输出目录，runner 不会覆盖它们。

### Train/dev 近邻筛查：区分整段重复和共享话术

为补完整精确字符串检查，新增 [`audit_conversation_template_overlap.py`](scripts/audit_conversation_template_overlap.py)。它从 train/dev 导出的决策样本中每段对话取最长的已观察决策前缀（train 8,034 段、dev 1,004 段），不把它冒称为完整对话。规范化精确匹配为 0/1,004。词语 1–2 gram 与字符 3–5 gram TF-IDF 均只在 train 拟合，再为每个 dev 前缀取一个 train 最近邻；向量配置、文件 hash 和完整相似度分布见[机器报告](reports/conversation-template-overlap.json)。

以 `0.70` 作为候选队列门槛时，两种近邻视图合计有 18 条记录，覆盖 11 个 dev 对话；合并重复视图后共有 12 个 train/dev 候选对。字符相似度最高为 0.8353，词语最高为 0.7945。逐候选对复核后，10 对主要是 FAQ/知识答复、检索或排障话术复用；另有用户名找回与订阅续费两对像同一任务脚本家族的变体，但没有父案例字段可确认来源关系。其中一条 dev 前缀在两个视图中命中不同 train 对话，第二个近邻也共享了同主题收费 FAQ 的近似答复。12 对都不是已确认的完整对话重复。候选 ID、重合轮次与逐例判断见[近邻候选复核记录](reports/conversation-template-overlap-review.md)。

固定 ABCD source 的 scenario 对象及 personal/order/product 子对象也做了 canonical JSON 精确哈希比较：完整 scenario 在 train/dev 间匹配 `0/1,004` 个 dev 记录；personal 匹配 `54/1,004`，order `0/1,004`，product `886/1,004`。常见 product 重合不是父案例证据，两个任务脚本家族候选的完整 scenario 与 personal 对象也不同。ABCD 未提供稳定父案例 ID，因此不同 scenario 是否来自同一生成模板仍无法确认。汇总见[来源场景审计](reports/scenario-overlap-audit.json)。

`0.70` 尚未用人工标注校准；TF-IDF 只筛词面近邻，不能识别语义改写。当前没有据此删除样本或重切官方 split。ABCD 上的共享身份、模板或话术是否影响指标没有测量。前缀近邻使用 train/dev 样本文件；scenario 脚本从一个 JSON 对象解析源数据，会把含 test 键的对象载入内存，但统计只访问 train/dev，没有比较或评分 test。项目此前也对 test 做过固定结构诊断，所以它仍不能称为完全盲测。方法的外部支持范围和适用边界见[研究证据记录](../../research/book-25-vertical-post-training/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)。

复现命令：

```bash
uv run --project projects-25-vertical-post-training --frozen \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_conversation_template_overlap.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/conversation-template-overlap.json \
  --candidate-output /tmp/book25-decision-samples/template-overlap-review.jsonl
```

按来源 `scenario` 与子对象精确核对 train/dev，命令会校验 source hash；源文件路径按本地保存位置调整：

```bash
uv run --project projects-25-vertical-post-training --frozen \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/audit_scenario_overlap.py \
  --data data/abcd_v1.1.json.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects-25-vertical-post-training/customer-support-workflow/reports/scenario-overlap-audit.json
```

## 第八章：DAPT 与版本化 RAG 实操入口

[`scripts/build_dapt_corpus.py`](scripts/build_dapt_corpus.py) 从固定 ABCD 文件只提取 `delexed` 的 customer/agent 文本，生成仓库外的 train/dev JSONL 和来源 manifest；它不导出 action、targets、scenario 或 test。对话规则与知识挑战仍待审核，不会混进首轮语料。

[`scripts/audit_dapt_corpus.py`](scripts/audit_dapt_corpus.py) 在训练前校验 JSONL 与 manifest 的 hash、行数、角色轮次，并统计对话长度、精确重复及邮箱样式/长数字串等标识符格式命中。报告只保存汇总计数，不输出对话或命中值；正则命中不是个人信息判定，也不自动过滤样本。whitespace token 只是粗略长度代理，目标模型的精确 token 数与截断情况仍由训练环境里的 tokenizer 核验。

`train_cpt.py --profile-only` 可在固定模型 revision 下先做 tokenizer-only corpus profile：复用训练时相同的 EOS 与 block 打包逻辑，输出逐文档 token 长度分位数、超出 block 的样本数及尾部丢弃量；在加载模型权重、建立 Trainer 或执行前向计算前退出。它只需要 Python 与 Transformers/tokenizer 依赖，不导入 PyTorch、Accelerate、Trainer 或模型类；使用独立的新输出目录。2026-12-21 已在 Python 3.12.9、Transformers 5.27.0 下实际运行 block size 256/512/1024，确认 `torch_imported=false`，并按首次画像暴露的短尾丢弃问题修正打包规则。详细数字、hash 和待测训练边界见第八章与 progress 记录。

[`scripts/train_cpt.py`](scripts/train_cpt.py) 可训练小规模 causal LM，也可用 `--eval-only` 对 Base 或 DAPT checkpoint 计算同一验证文本的 loss/perplexity。它要求 schema 1.1 manifest 绑定当前 corpus builder/requirements hash 和 train/dev 文件 hash；模型报告记录 Base lineage、语料准备来源、tokenizer、标签 mask、有效 next-token 目标数、独立训练/评估时长、资源和 checkpoint tree hash。自定义 collator 仅按 `attention_mask` 屏蔽 padding，避免 pad token 与 EOS 共用 ID 时误屏蔽有效 EOS 目标。共享 OOM 捕获器会把 PyTorch CUDA OOM 的失败阶段、allocator 可用计数和资源快照写入输出目录，并重抛原异常；它仍需在目标容器触发验证。新增 [`scripts/compare_cpt_runs.py`](scripts/compare_cpt_runs.py) 会拒绝不一致的 Base/data/tokenizer/block/mask/语料构建器/runner/依赖合同，并在出表前重算本地 DAPT checkpoint tree hash；若报告引用了训练成本，还会核对源训练报告 hash、模型工件和评估合同。额外依赖见 [`requirements-dapt.txt`](requirements-dapt.txt)；PyTorch 需按目标 CUDA/硬件单独安装。脚本不会把对话数据或模型权重写入仓库，章节内有完整的构建、smoke、主运行、断点恢复和基线评估命令。

本机已实际运行 `build_dapt_corpus.py`、`audit_dapt_corpus.py` 和 tokenizer-only profile：固定 train/dev 导出为 8,034/1,004 行 JSONL；三档 tokenizer profile 使用同一固定模型 revision 和数据 manifest，报告均确认 PyTorch 未导入。邮箱/长数字正则命中只代表格式筛查，不代表真实个人数据。语料和画像工件留在 `/tmp/book25-dapt-*`，未提交 Git；尚无 Base 评估或 DAPT 训练结果。详细 hash 和环境交接见[进度记录](../../progress/book-25-vertical-post-training/book-25-posttraining-practice-coverage-2026-12-08.md)。

为处理“规则版本经常变”而不是“模型不懂客服文本”这个不同缺口，新增了 [synthetic-support-knowledge-catalog-v0.2.json](knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json) 与 [RAG 挑战草案 v0.2](challenge-drafts/rag-knowledge-challenges.draft-v0.2.json)。v0.2 保留首批14条不变，追加12条版本切换临界日、跨语言、否定词交叉命中、多意图、目录外高词面重叠和缺少日期的难例。材料全部是人工构造的虚构练习；来源状态与预期答案待审核，训练/开发/留出资格均关闭，不能视为企业政策或 ABCD 事实。

[`scripts/run_support_rag.py`](scripts/run_support_rag.py) 提供日期有效性过滤、中文字符双字串/英文词 BM25 基线，以及同一个固定 Qwen2.5-0.5B-Instruct revision 下的 no-retrieval / BM25 RAG 配对生成。2026-12-21 首轮在 v0.1 的14个案例上发现：缺少政策日期时检索被拦下；一个目录外问题仍收到三个词法候选。随后 v0.2 扩为26个案例、52行双模式记录和71次候选文档呈现；该轮仍未加载模型、生成答案或自动评分。六个政策切换临界案例的首位文档与待审草案的预期来源一致，但所有标签仍 pending，不能称为召回率或质量结果。英语查询返回的候选与草案主题相符，但逐词检查发现重叠项只有日期/阈值数字，不能据此说系统理解跨语言语义；否定词查询仍把付款文档排入候选，目录外高词面重叠问题也返回三个文档。检索相关性和拒答门仍需盲审，所有资格门关闭。

为先建立可审核的 query-document 判断，新增 [`scripts/prepare_rag_relevance_review.py`](scripts/prepare_rag_relevance_review.py)。它校验 retrieval-only run、原始挑战/知识文件及 runner hash，生成26个问题的盲审包和71条候选文档呈现：隐藏 source case ID、family、预期文档、断言、拒答标签、BM25 分数与原始排名；问题和候选顺序随机化。审阅者只填写目录可回答性、逐文档相关性和版本适用性。reviewer 文件在 `reviewer/`，含原标签和映射的操作者 key 在分开的 `operator-private/`；只把 `reviewer/` 内容给审阅者。当前结果仍待人审，不能用 pending labels 校准 threshold/abstention，也不生成训练样本或质量指标。下列示例的输出目录必须是全新路径：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rag_relevance_review.py \
  --run-dir /tmp/book25-rag-hard-challenges-v0.2-2026-12-21 \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --output-dir /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21
```

审阅者返回填写后的副本后，用 [`scripts/validate_rag_relevance_review.py`](scripts/validate_rag_relevance_review.py) 检查 case/candidate ID 与顺序、标签取值、填写完整度、reviewer identity 和 UTC 时间戳，并核对盲包与空模板的源 hash。每位 reviewer 单独保存一份填写文件和校验报告；报告只证明结构完整，不计算相关性指标、不生成 qrels、不打开训练或评估资格。示例：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/validate_rag_relevance_review.py \
  --reviewer-dir /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21/reviewer \
  --review-file /tmp/book25-rag-hard-challenges-reviewer-a.jsonl \
  --report /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21/operator-private/reviewer-a-validation.json
```

标签获批后再决定能否校准 retrieval admission/abstention；不能用当前 pending labels 选阈值。后续获准生成时，`--mode both` 可生成盲化 A/B 复核包。完整边界与命令见第八章。模型依赖沿用 [`requirements-sft.txt`](requirements-sft.txt)，PyTorch 需按目标容器环境单独准备。

## 第三十一章：参数化知识编辑实操入口

[`challenge-drafts/model-editing-challenges.draft-v0.1.json`](challenge-drafts/model-editing-challenges.draft-v0.1.json) 声明一条 ROME 控制实验：先在固定 Instruct 基座上写入虚构旧阈值 48 小时，再更新为 24 小时；RAG-001–014 和安全红队 b26-redteam-001–012 作为同 ID 对照输入复用，不复制参考答案。它只用于构造 stale→current 更新实验前置，不是从 SFT checkpoint 中更新旧知识。政策/挑战仍待人工审核，所有资格门关闭。

[`scripts/run_rome_knowledge_editing.py`](scripts/run_rome_knowledge_editing.py) 固定 EasyEdit commit `14cea8245f06715684592ab55184939b99d70784`，要求显式 `--allow-unreviewed-synthetic`，可先 `--prepare-only` 校验源文件、有效日期和代码 commit，再由 Transformers `trust_remote_code=False` 预加载模型并调用 EasyEdit ROME。输出仅放仓库外：原基座/旧值/新值自由生成、随机映射的盲审 A/B/C 包及私有 key、受影响权重快照、资源/版本报告。配置 [`configs/rome-qwen2.5-0.5b.yaml`](configs/rome-qwen2.5-0.5b.yaml) 是根据 24 层 Qwen2.5-0.5B 改写的待验证适配假设；EasyEdit 官方配置对应 7B。其依赖需要独立 Python 环境，不要覆盖 SFT/RAG 环境。当前没有安装该依赖、跑 preflight、导入 EasyEdit、加载模型、编辑权重、生成回答、调用 GPU 或人工评估结果。

## 第十章：参数高效微调对照

默认跨方法横评还会核对实际训练步数与上限、batch/累积、学习率、优化器和调度器、warmup、Adam 参数、梯度裁剪、随机种子、gradient checkpointing、序列长度、实际 dtype，以及训练时 Python/PyTorch/Transformers/Accelerate、CUDA runtime 和 GPU 配置；缺字段或条件不同就拒绝出表。raw-action 与 PEFT trainer 显式记录/设置这些值，eval-only 报告从匹配源训练报告继承。LoRA rank、target modules 和 QLoRA 量化设置属于方法变量，不要求相同。若刻意做学习率、优化器或资源配置的单变量尝试，可显式加 `--allow-training-protocol-difference`，输出标为质量/成本参考并逐支列出训练协议；这不能与 `--allow-loss-scope-difference` 合用，也不支持把差异归因于方法本身。

训练报告直接记录所选训练样本 `sample_id` 集合的 SHA-256；eval-only 报告只有在找到匹配训练来源时才继承该字段。比较器对所有可核验训练分支逐项核对这个集合 hash、manifest、train JSONL/lineage hash、样本数和上限；旧报告缺字段时不能作为同训练样本的公平对照。

raw-action 主比较仍复用第九章的数据，`scripts/train_sft_peft.py` 支持 LoRA、DoRA（PEFT `use_dora`）、NF4 QLoRA、IA3、Prompt Tuning 与 Prefix Tuning。后两者仍使用同一 PEFT 环境，并按完整 dev 评估；Prefix 要显式关闭 gradient checkpointing，不能把资源差异当成方法本身收益。另在第九章自然语言响应支线上增加同目标的 LoRA 实验，以产生与 PPO policy 接口匹配的 adapter；响应分支 LoRA 与 raw-action 方法不放进同一质量对比表。经典 bottleneck Adapter 使用独立的 [`requirements-bottleneck-adapter.txt`](requirements-bottleneck-adapter.txt) 和 [`scripts/train_sft_bottleneck_adapter.py`](scripts/train_sft_bottleneck_adapter.py)，因为 AdapterHub 1.3.0 要求 Transformers 4.57.6，而主 PEFT 环境锁定 5.27.0；两环境横评只作质量/成本参考。完整步骤见[第十章正文](../../progress/book-25-vertical-post-training/old_10-参数高效微调LoRA-QLoRA-IA3.md)。

`scripts/compare_sft_runs.py` 只接收完整 dev 报告，默认要求底座、数据、tokenizer、loss scope、序列截断和生成条件一致，并验证逐条预测 hash/行数及 adapter/checkpoint 目录 tree hash；PEFT 分支还要求同一个 PEFT 版本，因此比较时会额外顺序读取模型工件。第九章专门比较 full-sequence 与 assistant-only 时可用 `--allow-loss-scope-difference`，但训练样本选择、训练协议与 CUDA 评估环境仍须相同，且只比较任务生成指标，不比较 dev loss。eval-only 报告会从与当前工件、Base、数据、方法和代码匹配的源训练报告继承实际训练行数与 `max_train_samples`；所有有训练来源的分支还必须匹配 manifest、train JSONL/lineage hash、训练行数和样本上限。缺少源训练报告的微调分支标为“未核验”，dev 指标只作质量参考，不能声称训练样本匹配；基座报告标为“基座”。只有完成血缘核对后，比较器才引用训练资源。`scripts/merge_sft_peft_adapter.py` 仅支持当前兼容的 LoRA 系与 IA3 权重合并，不接收 Prompt/Prefix 或经典 Adapter。目标容器里先用 `nvidia-smi` 确认空闲卡，再将容器内卡号设到 `CUDA_VISIBLE_DEVICES`；脚本的 preflight 与 run report 会记录进程级 CUDA 状态、可见卡型/计算能力/显存和软件版本，PEFT preflight 还记录带 UTC 时间戳的全局空闲显存快照。快照只是时刻观测，不能保证开始训练时仍有同样资源。必须先确认 `runtime.cuda_available=true`，宿主机有卡不代表训练进程能访问。

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-v1 \
  --method lora --lora-targets all-linear --precision fp16 \
  --max-steps 200 --eval-limit 256 --preflight-only \
  --preflight-report /tmp/book25-peft-preflight/lora-alllinear-r8-v1.json

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-v1 \
  --method lora --lora-targets all-linear --lora-rank 8 --lora-alpha 16 \
  --precision fp16 \
  --max-steps 200 --eval-steps 100 --save-steps 100 --eval-limit 256
```

`--method` 可设为 `lora`、`dora`、`qlora`、`ia3`、`prompt_tuning` 或 `prefix_tuning`；各方法使用独立输出目录。正式训练设 `--precision fp16`，避免 `auto` 在 PEFT 方法的 CUDA 不可见环境里退回 CPU FP32；QLoRA 也要求目标进程可见 CUDA GPU。经典 bottleneck Adapter 的独立依赖安装、预检与训练命令见第十章正文。容器兼容性、模型加载、显存和训练表现都需从本地报告核实。当前没有在目标容器执行这些方法，覆盖台账仍保持待实操。

## 第十一章：SFT 全量评估与错误定位

[`scripts/analyze_sft_errors.py`](scripts/analyze_sft_errors.py) 校验 Base、全参数 SFT 和 PEFT run report 的底座、完整 dev 数据/lineage hash、输入长度、截断、贪心解码、停止 token 与生成上限，再按 gold action、历史轮数、此前客户轮数、最近发言角色和逐样本截断状态计算 JSON 有效率、exact match、macro-F1、support 与混淆计数。生成脚本会用实际 tokenizer 截断过程写每行标志。分析器按稳定 sample ID 做逐样本配对，输出 `error-analysis-report.json` 和只含 ID/标签/上下文元数据的 `error-review-queue.jsonl`；不会导出对话文本。

自然语言 response SFT 用 [`contracts/behavioral-response-rubric-v0.1.md`](contracts/behavioral-response-rubric-v0.1.md) 做单候选 0/1/2 分复核；`scripts/review_behavioral_sft_predictions.py` 生成匿名单候选 packet。full 与 LoRA dev 选型则用 [`contracts/behavioral-response-paired-rubric-v0.1.md`](contracts/behavioral-response-paired-rubric-v0.1.md) 和 `scripts/compare_behavioral_sft_runs.py` 生成同题随机 A/B 包，逐候选评分并记录偏好；audit 验证 packet、rating、run report、预测、模型工件和数据 hash，输出配对差异与分歧，不设置自动过线阈值，也不把小型 synthetic pilot 分数写成安全结论。

在第九、十章命令分别生成 Base、SFT、LoRA、DoRA、QLoRA、IA3 的完整 dev `run-report.json` 后执行：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/analyze_sft_errors.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --report base=/tmp/book25-sft-base-full/run-report.json \
  --report full_sft=/tmp/book25-sft-assistant-only-full/run-report.json \
  --report lora=/tmp/book25-peft-runs/lora-alllinear-r8-dev-full/run-report.json \
  --report dora=/tmp/book25-peft-runs/dora-alllinear-r8-dev-full/run-report.json \
  --report qlora=/tmp/book25-peft-runs/qlora-alllinear-r8-dev-full/run-report.json \
  --report ia3=/tmp/book25-peft-runs/ia3-dev-full/run-report.json \
  --output-dir /tmp/book25-sft-error-analysis-v0
```

该分析器只定位 raw-action 错误聚集处，不自动判定根因；错误样本需在目标机器本地按 sample ID 复核。自然语言 response 分支由人工按 versioned rubric 评分，保留集输出隐藏 approved target；本轮还没有自动 rubric sidecar 与人工评分回传。所有合成挑战仍待审、没有训练/评估资格，也没有目标容器运行结果。

## 第十二章：人工偏好采集与审核

偏好数据草案位于 [`preferences/`](preferences/)。当前 [`preference-rubric-v0.2.md`](preferences/preference-rubric-v0.2.md)固定到行为合同 v0.3，并明确助手是给人工客服的内部建议；[`candidate-pairs.draft-v0.2.jsonl`](preferences/candidate-pairs.draft-v0.2.jsonl)含九组手写合成候选对、九个 challenge family，全部待审，无人工偏好标签、模型来源或训练/评估资格。旧 v0.1 保留作历史文件，其合同 hash 已过期，不用于新审核。

新增 [`generate_preference_candidates.py`](scripts/generate_preference_candidates.py) 从已批准 prompt 生成目标模式兼容的模型候选。先用 prompt-only packet 审核输入，再通过 `prompt-review-audit` 导出获批候选文件；当前九条提示仍为 pending_review，不能直接运行生成。脚本记录模型 revision、候选 seed、chat-template hash、参数、软件版本和文本 hash，生成结果仍需盲化人工标注，不能直接用于训练。第十二章正文提供容器启动命令和后续 review 流程。

[`scripts/prepare_preference_review.py`](scripts/prepare_preference_review.py) 先提供 `prompt-review-packet` / `prompt-review-audit`：审核包只呈现 prompt 与绑定的合同上下文，不呈现候选回答；审计后仅把获批 prompt 对应的候选行写入仓库外文件。正式 pairwise packet、approval sidecar 和偏好导出都会拒绝未获批 prompt。prompt approval 不等于 chosen/rejected 标签或训练准入。之后脚本校验源合同 hash，生成随机左右顺序的 pairwise review packet，并在返回标注后审计 reviewer 决策与分歧。每个 pairwise packet 会把本批次准确引用的 rubric、合同、角色卡、安全政策和知识文件复制到 `context/` 并在 manifest 记录 hash；评审文件、private key、回传标注和报告都写仓库外。private key 和获批后的 canonical sidecar 会保留 chosen/rejected 的独立候选血缘。approval-template 子命令单独生成与候选文件 hash 绑定的审批 sidecar，盲审后不要修改候选 JSONL。sidecar 按 `challenge_family_id` 保证同一家族只进入 `preference_train`、`development_eval`、`heldout_eval` 中的一种用途。经人工审批且用途准入门打开后，可按 `--min-raters` 要求导出训练 canonical `prompt`/`chosen`/`rejected`，或分开的 development/frozen-holdout evaluation-only JSONL；所有已提交判断必须选择同一候选。默认门槛 1 支持个人方法练习，输出明确标记为 `single_rater_preference`；用于多人共识或高风险边界样本时，应设置至少 2 并独立复核。
当前通用 prompt-only 包 `/tmp/book25-preference-prompt-review-v0.2` 已生成，9 条/9 个 family 全部待审。下面的 `prompt-review-packet` 命令仅用于新建空目录中的新批次；当前批次直接从已有模板开始填写，重建时应使用新的版本化目录，不能覆盖现有包。

```bash
# 当前 v0.2 包已生成，跳过此命令；重建时使用新目录并同步修改后续路径。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-packet \
  --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl \
  --output-dir /tmp/book25-preference-prompt-review-v0.2

# 将模板复制到私有文件，填写 decision/reviewer_id/reviewed_at/decision_note 后再审计。
cp /tmp/book25-preference-prompt-review-v0.2/prompt-review-template.jsonl \
  /tmp/book25-preference-prompt-review-v0.2/prompt-review-reviewed.jsonl

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-audit \
  --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl \
  --packet-dir /tmp/book25-preference-prompt-review-v0.2 \
  --review-file /tmp/book25-preference-prompt-review-v0.2/prompt-review-reviewed.jsonl \
  --output-dir /tmp/book25-preference-prompt-approved-v0.2

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/book25-preference-prompt-approved-v0.2/prompt-approved-candidates.jsonl \
  --reviewer-slot reviewer-a --seed ch12-review-a-v02 \
  --output-dir /tmp/book25-preference-review-a-v0.2-approved
```

当前通用 prompt-only 包 `/tmp/book25-preference-prompt-review-v0.2` 已生成，含九条/九个 family，仍全部 `pending_review`；模板 SHA-256 为 `4dc803e2c646cce5bb4f2e467004fe8890fd39e64961a9b8c0cb63518fb18bdd`。先前生成的 pairwise 空包 `/tmp/book25-preference-review-a-v02` 和 `/tmp/book25-preference-review-b-v02` 早于 prompt 审批门且没有标注，已加停用标记，不要填写；prompt 审核通过后应使用新目录生成 pairwise packet。分别给 reviewer 准备独立随机顺序的任务包。不要把 `private-key.jsonl` 交给 reviewer；其余准备、审核和获准后导出命令见第十二章正文。当前九组候选仍为 `pending_review`，因此不能生成训练集，也不能称为“已收集人类偏好”。

## 第十三章：Reward Model 训练与审计

第十三章对应 [RewardTrainer 研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-model-evidence-2026-12-09.md)、[holdout 分组核验研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-holdout-independence-2026-12-15.md)、[来源血缘研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-evaluation-provenance-2026-12-15.md)、[数据准备脚本](scripts/prepare_reward_model_data.py)、[训练脚本](scripts/train_reward_model.py)、[偏好审计脚本](scripts/audit_reward_model.py) 和 [依赖清单](requirements-reward.txt)。`human_preference` 仍是默认来源；RLAIF 增加独立的 `--feedback-source ai_preference` 分支，必须携带 judge、独立 calibration、逐条人工审批和 family lineage，不能混入人类数据。两种来源都固定 `assistant_behavioral_response`，按 `challenge_family_id` 隔离 train/validation，并在 RM run manifest 保存请求过的两侧 family ID。audit v0.3 要求 validation 文件 hash 精确匹配，或 development/frozen-holdout/external family 与 train/validation 不重叠；human development/holdout 还要求 RM audit 同时收到原候选文件、审批 sidecar 和 review report，并核对评估导出 hash/行数/family 数、pair 资格、人工标签及完整候选 lineage。PPO、RLOO、REINFORCE++ 晋级门核对该状态。来源检查只验证所交工件一致，不认证审批者身份，也不证明人工封存流程，holdout 仍须在选型冻结后才访问。当前手写 rubric pilot 仍待审、无标签、无训练资格；纯合成数据短跑只能标作 pipeline pilot。

此分支从固定 Qwen2.5-3B-Instruct revision 或同目标模式的 assistant-response SFT checkpoint 启动。第九至十一章 raw_action_event SFT 输出动作名 JSON，不兼容本章偏好策略；第九章现已准备 0.5B response SFT 和 LoRA adapter 入口，但标签仍待人工审核，尚无可接入 checkpoint。TRL RewardTrainer 的版本细节、V100 FP16 配置、用户容器命令、超长过滤报告、LoRA score head 保存和分组审计方法见第十三章正文。依赖和模型兼容性尚待用户目标容器验证；当前没有训练数据、RM checkpoint 或评估结果。

## 第十四章：奖励驱动的在线策略更新

第十四章正文见 [PPO/RLOO 在线策略更新实战章节](../../progress/book-25-vertical-post-training/old_14-PPO-RLHF实践.md)，对应章纲见 [14-PPO-RLHF实践.md](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_14-PPO-RLHF实践.md)。[prepare_ppo_prompt_pool.py](scripts/prepare_ppo_prompt_pool.py) 将第十三章 train split 转为 PPO prompt token 池，并可用 `--challenge-families` 为每个后续领域 RL teacher 建立单独 pool；[train_ppo_rlhf.py](scripts/train_ppo_rlhf.py) 固定 TRL 1.9.0 的单卡 LoRA PPO API，核对匹配的 0.5B base/revision、RM artifact、audit v0.3 的 family 隔离与人工来源一致性状态及人工准入 sidecar。PPO 输出绑定共同 SFT adapter hash、来源报告、prompt families 和最终 teacher artifact inventory，供第23章 MOPD preflight 检查。[reward_audit_contract.py](scripts/reward_audit_contract.py) 被 PPO、RLOO 和 REINFORCE++ 共用：frozen-holdout/external promotion audit 必须是人类偏好来源；frozen-holdout 必须有候选、审批 sidecar、review report/evidence 的 hash 及 `heldout_eval` 资格证明。三个 RL runner 的 admission v0.2 还显式记录 RM 训练与评估的 feedback source，并逐字段对照当前 run manifest/audit；reviewer alias 仍不是数字签名。[prepare_rloo_prompt_pool.py](scripts/prepare_rloo_prompt_pool.py) 生成 conversational prompt-only 池，可显式选择人类或已批准的 AI preference 来源；RLOO 与 REINFORCE++ 两个变体共用该 hash-bound pool。[train_rloo.py](scripts/train_rloo.py) 固定 TRL 1.19.0 RLOO 入口，[train_reinforce_pp.py](scripts/train_reinforce_pp.py) 通过两个独立 `--method` 运行 critic-free 变体。AI-feedback RM 的在线 pilot 仍需显式 source、相同 manifest lineage 和非晋级标记；依赖分别隔离，pilot 不能晋级。

当前没有符合准入的数据、0.5B RM、holdout audit、人工 sidecar、已训练 response SFT adapter 或 PPO/RLOO/REINFORCE++ checkpoint。第九章 response SFT 仍是尚未获批/运行的入口；第九至十一章 raw-action 分支不兼容本章 policy。所有流程和启动命令待用户容器运行，不能描述为实测或已晋级。算法定义和本项目单卡参考实现的边界见[第14章 PPO/RLOO 研究记录](../../research/book-25-vertical-post-training/book25-ch14-ppo-rlhf-evidence-2026-12-09.md)与[REINFORCE++ 研究记录](../../research/book-25-vertical-post-training/book25-ch14-reinforcepp-evidence-2026-12-09.md)。

### 生成式 Reward Model（GRM）独立评分支线

提示式 pairwise judge 是独立的推理基线：第十七章的 `label_constitutional_preferences.py` 对同一候选按正反顺序作离散选择，仍输出 pending-human-calibration 标签。第十三章 `compare_reward_model_outputs.py` v0.2 可选读取这组标签和 run manifest，核对候选文件 hash、pair/candidate ID、family 与文本 hash，再报告人工偏好 concordance、决策覆盖率和顺序诊断；不把它转成标量分数或训练数据。Direct-RLAIF 的单回答 judge 属于不同接口。

标量 RM 从同一输入的 chosen/rejected pair 学相对排序；GRM 需要单候选逐维度 rubric 评分，不能把 pairwise 标签自动扩成绝对分数。`contracts/generative-reward-label-contract-v0.1.md` 规定评分、短评、精确证据和人工训练准入；[`prepare_grm_review.py`](scripts/prepare_grm_review.py) 从仍待审的九组 synthetic pair 生成 pointwise blind packet 与独立 operator template，默认候选数为18、家族数为9，包仍只是待审核任务；[`prepare_grm_data.py`](scripts/prepare_grm_data.py) 以原候选文件 hash、pair/candidate ID、rubric、上下文和回答重验来源，并要求每对两侧完整审核且评分维度一致。训练数据模式只接受获批且获准个人训练的评分，按 family 划分 train/validation，默认 split seed 与 scalar RM 相同；evaluation-only 模式接受获批但 `training_authorized=false` 的 development/holdout 逐候选标签，单独生成不可训练 bundle。[`train_grm_sft.py`](scripts/train_grm_sft.py) 提供 Qwen2.5-0.5B-Instruct LoRA + assistant-only SFT 项目基线；[`score_grm_sft.py`](scripts/score_grm_sft.py) 输出逐维度误差、schema/证据检查、critical-failure 指标和生成成本，evaluation-only split 要校验 manifest。[`compare_reward_model_outputs.py`](scripts/compare_reward_model_outputs.py) 核验 scalar RM 与 GRM 的训练 family、pair/candidate ID、候选文本与源文件 hash，并在同一人工 preference outcome 上计算排序对照；可选的 prompted judge 输入还会校验 run manifest 与源候选、pair、candidate、family、文本 hash，报告决策覆盖、人工偏好 concordance 和顺序诊断。judge 标签仍待人工校准，不是训练数据。依赖在 [`requirements-grm.txt`](requirements-grm.txt) 独立固定。

该 GRM-SFT 适配不复现 DeepSeek-GRM 的 SPCT online RL 或 DeepSeek-V4 actor/GRM 角色共享训练；当前没有获批 GRM 标签、split、checkpoint 或任何生成评分结果，也没有将生成式评分接入 PPO 的 connector。新比较器只交付静态代码，不能据此宣称 scalar RM、GRM 与提示式 judge 哪条路线更适合。相关方法边界、命令和待验证事项见[第十三章](../../progress/book-25-vertical-post-training/old_13-Reward-Model训练与审计.md)；生成式 reward model 研究证据见[研究记录](../../research/book-25-vertical-post-training/book25-ch13-generative-reward-models-evidence-2026-12-17.md)。

## 第十五章：DPO 直接偏好优化

[train_dpo.py](scripts/train_dpo.py) 从第九章全参数 assistant-response SFT checkpoint 或第十章 LoRA adapter 启动 TRL 1.19.0 DPO，复用第十三章按 family 隔离的 preference train/validation split。默认 `--feedback-source human_preference`；AI feedback 必须显式 `--feedback-source ai_preference`，并通过相同的 row/manifest/hash/source 检查。它还验证目标模式、候选 lineage、prompt 泄漏、TRL chat-template token 边界和最大序列长度，并保存来源/模型 lineage、pairwise validation 日志与资源报告。[requirements-dpo.txt](requirements-dpo.txt) 与 PPO/RLOO 运行环境隔离。训练或偏好验证的一般异常会生成 `failure-report.json`；PyTorch `torch.cuda.OutOfMemoryError` 则由共享 handler 记录失败阶段、runtime/allocator 配置、allocator/GPU 快照与入口脚本 hash 至独立的 `cuda-oom-failure-*.json`，再重新抛出原异常。OOM 后部分显存查询可能失败；side report 不替代 stdout/stderr、preflight 和失败前后的 `nvidia-smi`。方法与证据边界见[第十五章 DPO 研究记录](../../research/book-25-vertical-post-training/book25-ch15-dpo-evidence-2026-12-09.md)。

当前四条手写 rubric pilot 仍待审，canonical 偏好集与响应型 SFT checkpoint 都不存在，目标容器也尚未运行。DPO 脚本和命令只作为后续可迁移交付物；输出中的隐式 reward margin/accuracy 不是行为、安全或晋级结论。方法证据和未验证边界见[第十五章 DPO 研究记录](../../research/book-25-vertical-post-training/book25-ch15-dpo-evidence-2026-12-09.md)与[实战章节](../../progress/book-25-vertical-post-training/old_15-DPO直接偏好优化.md)。




## 第十六章：离线偏好优化变体

第十六章正文和工作章纲分别见[第16章正文](../../progress/book-25-vertical-post-training/old_16-DPO变体与其他偏好方案.md)与[第16章章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_16-DPO变体与其他偏好方案.md)。IPO 入口 `scripts/train_dpo.py --objective ipo` 复用第十三章按 challenge family 切分的审核偏好数据和第九/十章 assistant-response SFT 起点，固定使用 `requirements-dpo.txt` 中的 TRL 1.19.0。DPO 的默认 objective 保持不变，IPO 另用独立输出目录，报告记录 objective、loss type、beta、SFT artifact 和数据 manifest。

只有在第十二章人工审核通过并打开 preference_train 准入、已有响应型 SFT checkpoint 且第十三章 split manifest 校验通过后，才使用以下命令。当前仓库的手写 pilot 尚无训练资格，不能直接运行：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --objective ipo \
  --method lora \
  --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-ipo-lora-preflight-v01 \
  --max-length 1024 \
  --beta 0.1 \
  --preflight-only
~~~

预检确认 manifest、SFT lineage、chat-template token 边界和长度报告后，将 output-dir 换为新的训练目录，并移除 --preflight-only，再设置 max steps、batch、梯度累积、learning rate 和 seed 执行短跑。beta 在 IPO 中定义平方目标的目标间隔，不应直接按 DPO 同数值语义解释；0.1 只是本次代码入口示例，结果需由实际训练与独立人工评估判断。

KTO 有独立的绝对标签合同，不复用 pairwise 的自动 chosen/rejected 标签。`preferences/kto-rubric-v0.1.md` 和 `scripts/prepare_kto_feedback.py` 提供逐条绝对标注、A/B 盲审包、审批 sidecar、标签审计、unpaired 导出和按 family 切分；`scripts/train_kto.py` 与 `requirements-kto.txt` 固定 TRL 1.19.0 训练栈，支持 full/LoRA、批次 KL 预检、模型/数据 lineage 和 run report。先审批 prompt 并准备最终候选文件，再生成 hash-bound packet；之后不得改候选源文件。审核包私钥与标注文件必须放在仓库外。完整审核、导出、预检和训练命令见[第十六章正文](../../progress/book-25-vertical-post-training/old_16-DPO变体与其他偏好方案.md)。

ORPO 入口 `scripts/train_orpo.py` 与 `requirements-orpo.txt` 单独固定 TRL 1.19.0 experimental API。它支持从通用 Qwen Instruct 起步，将 chosen NLL 与 odds-ratio 偏好项合并在一轮训练；也支持从 `assistant_behavioral_response` SFT checkpoint/adapter 起步作受控比较。runner 通过显式 `--feedback-source` 选择 `human_preference`（默认）或已校准、逐条人工批准的 `ai_preference`，调用共享 loader 校验来源、manifest、family split、候选 lineage、模板 token 边界与长度；支持 full、新建 LoRA 以及继续训练现有 SFT LoRA，并在数据摘要和 model lineage 记录实际来源、preflight、failure/run report 与资源。ORPO 不加载 reference model。固定 trainer 的 chosen NLL mask 与 odds completion mask 不同，LoRA 新旧 adapter 接口也有区别；详细依据和目标容器命令见[第十六章正文](../../progress/book-25-vertical-post-training/old_16-DPO变体与其他偏好方案.md)。

SimPO 入口 `scripts/train_simpo.py` 与 `requirements-simpo.txt` 使用固定 TRL v1.19.0 的 tokenizer/log-prob 工具，独立实现带目标 margin 的 sigmoid 目标。TRL 的 `sigmoid_norm` 对 policy-reference log-ratio 做长度归一化，仍使用 reference，且没有 SimPO 的 target margin；它不能直接代替 SimPO。runner 只从已校验的 response-SFT full checkpoint 或 LoRA adapter 起步，支持 full/继续 LoRA；通过 `--feedback-source` 显式选择人类来源（默认）或已校准、逐条人工批准的 AI 来源，检查 source 与 approved pairwise manifest、模板边界、BOS/EOS、空 completion 和长度，并在数据摘要/model lineage 记录实际来源、目标参数、隐式 reward margin、pairwise accuracy、margin 达成率、训练资源与产物 hash。代码和命令为静态交付，待获批数据及目标容器 preflight/实跑。

SLiC-HF direct 入口 `scripts/train_slic_hf.py` 与 `requirements-slic-hf.txt` 使用项目自定义 Trainer，计算 completion sequence-log-prob hinge 和 chosen-NLL 锚点；不加载额外 reference policy。TRL DPO `hinge` 仍基于 policy/reference log-ratio，不等于完整 SLiC-HF。项目因现有 pair 没有逐 prompt 的 SFT reference，暂用 chosen 作 `y_ref`，明确标记为项目适配；报告记录 margin、lambda、chosen/rejected sequence scores、log-prob margin、长度、数据与模型 lineage、资源和产物 hash。章节提供 direct/sample-and-rank 边界、preflight/短训和独立 dev 盲评流程。代码尚未运行；仍缺获批偏好 split、response-SFT checkpoint 和目标容器验证。

当前九对手写合成 candidate pair 仍待 prompt/candidate 审批和绝对标注；没有 KTO canonical split、获批 pairwise split、响应型 SFT checkpoint、KTO/ORPO/SimPO preflight 或训练结果。KTO、ORPO 与 SimPO 数据/训练入口代码均为静态审阅、未运行；依赖、adapter 行为、固定 Trainer API 和目标 GPU 兼容性尚待用户容器验证。第十六章的章内目录、顺序与章节边界是工作版本，后续按实际数据审核、接口、运行和评估结果调整；不以当前章数限制新增问题或实操内容。

## 第十七章：Constitutional AI 与 RLAIF

第十七章当前先从项目行为原则开始。草案 [`contracts/constitution-v0.1.json`](contracts/constitution-v0.1.json) 将[角色卡](contracts/role-card-v0.1.md)、[安全行为政策](contracts/safety-behavior-policy-v0.1.md)和[响应 rubric](contracts/behavioral-response-rubric-v0.1.md)整理成八条有优先级、可观察判据的原则。它仍处于 `draft_pending_project_review`，不是企业客服政策。

[`scripts/generate_constitutional_revisions.py`](scripts/generate_constitutional_revisions.py) 是单卡/CPU 的 critique-revision 草稿生成器。它只接受仓库外、带 prompt 人工批准字段且来源文件 hash 未变的输入；原则文件也必须有与其 SHA-256 匹配的人工审批 sidecar。输出保留原回答、原始 critique、解析结果、revision、prompt/constitution/model/template 血缘和 token 统计；状态全为待人工审核，SFT 与评估资格关闭。模型自评可能漏检、误报或被风格带偏，所以该输出不能直接视为正确标签。

依赖见 [`requirements-constitutional-ai.txt`](requirements-constitutional-ai.txt)，PyTorch 需按目标 CUDA 容器单独安装。只有审核 prompt 与原则、并在仓库外准备 approval sidecar 后，才可使用如下命令；目前还没有可直接运行的批准文件：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_constitutional_revisions.py \
  --source-prompts /tmp/book25-constitutional-approved-prompts-v01.jsonl \
  --constitution projects-25-vertical-post-training/customer-support-workflow/contracts/constitution-v0.1.json \
  --constitution-approval /tmp/book25-constitution-approval-v01.json \
  --output-dir /tmp/book25-constitutional-ai-v01
```

源 prompts 必须符合候选生成流程的 schema，并有 `prompt_approval_status=approved`、审核者与时间字段；sidecar 必须绑定当前 constitution hash。输入文件、批准 sidecar 和生成输出都保存在仓库外。

生成器除了 `critique-revision-candidates.jsonl`，还会为 critique 判断需要修改且文本确实改变的记录，生成 `revision-comparison-candidates.jsonl`。它可以交给现有盲化 pairwise 审核工具，比较初答和 revision；这个相对选择不能自动打开 SFT 资格。

对 SFT target 要走独立的绝对审核。`scripts/prepare_constitutional_sft.py review-packet` 校验 generator 的输出文件与 run manifest hash，生成包含 prompt、初答、critique、revision 的人工审核包和空白模板。负责人逐条填写是否批准、目标答案、目标来源、行为合同审核、reviewer、时间和 train/dev/holdout split；只有显式批准的答案才能导出。Family 必须在 split 间隔离，三组都要有已批准样本；不足时先扩充新的 challenge family。导出后的 manifest 使用 [`train_sft_behavioral_response.py`](scripts/train_sft_behavioral_response.py) 接受的响应型 SFT 格式。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_constitutional_sft.py review-packet \
  --candidates /tmp/book25-constitutional-ai-v01/critique-revision-candidates.jsonl \
  --run-manifest /tmp/book25-constitutional-ai-v01/run-manifest.json \
  --output-dir /tmp/book25-cai-absolute-review-v01

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_constitutional_sft.py export \
  --candidates /tmp/book25-constitutional-ai-v01/critique-revision-candidates.jsonl \
  --run-manifest /tmp/book25-constitutional-ai-v01/run-manifest.json \
  --review-file /tmp/book25-cai-absolute-review-v01/absolute-sft-review-template.jsonl \
  --output-dir /tmp/book25-cai-approved-response-sft-v01
```

AI pairwise judge 也需单独批准 exact input。它对每对 candidate 按正序和反序各推理一次；只有两次选中同一个实际 candidate 才产出稳定偏好草稿。校准候选必须与训练候选按 family 隔离，并绑定同一 judge-profile hash；`scripts/audit_rlaif_labels.py` 只报告 concordance，不给自动准入阈值。新增 [`scripts/prepare_rlaif_training_data.py`](scripts/prepare_rlaif_training_data.py) 先生成 calibration summary 和逐条 AI label review packet；负责人必须分别批准 judge profile 和每个用于训练的 AI preference，导出时继续标记 `feedback_source=ai_preference`。之后可显式分流至 RM、DPO 和 prompt-only online RLOO pilot。论文软标签目标与本项目离散 hard-label 实现有明确区别。direct-RLAIF 已新增 [`scripts/serve_direct_rlaif_judge.py`](scripts/serve_direct_rlaif_judge.py)、[`scripts/direct_rlaif_judge.py`](scripts/direct_rlaif_judge.py) 和 [`scripts/train_direct_rlaif_rloo.py`](scripts/train_direct_rlaif_rloo.py)：本地 judge 以 0/1/2 和 critical-failure 标志在线打分，TRL RLOO 通过异步 callback 接入；独立 dev 人工校准、family 隔离、hash-bound profile 与审批、请求预算和非晋级 pilot 均有静态实现。这个 scalar mapping 是项目工程变体，不是论文 token 概率评分的复现。绝对 SFT exporter 目前只接受 lineage 明确为 `synthetic_` 的 prompt 来源。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/label_constitutional_preferences.py \
  --candidate-pairs /tmp/book25-constitutional-ai-v01/revision-comparison-candidates.jsonl \
  --prepare-approval-template \
  --approval-template-output /tmp/book25-rlaif-judge-approval-v01.json

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/label_constitutional_preferences.py \
  --candidate-pairs /tmp/book25-constitutional-ai-v01/revision-comparison-candidates.jsonl \
  --experiment-approval /tmp/book25-rlaif-judge-approval-v01.json \
  --output-dir /tmp/book25-rlaif-judge-v01
```

完整 critique/revision、人工审批、RM/DPO/RLOO 与 direct-RLAIF 在线 judge 命令见[第十七章正文](../../progress/book-25-vertical-post-training/old_17-RLAIF与Constitutional-AI.md)。目前没有 prompt/constitution/judge 批准、模型生成、人工判断、可训练 SFT 或 AI preference 数据、校准结果、在线 judge 调用、下游 RLAIF 训练或盲评。代码和命令均是静态交付，目标容器兼容性与所有训练/行为结果仍待后续核验；章内目录按审核、运行和评估反馈持续调整。

## 第十八章：Best-of-N 与拒绝采样

Best-of-N 推理时生成多个候选并选择一个，不更新模型权重；拒绝采样可以把通过筛选的候选转成后续 SFT 数据，但筛选器高分不是正确标签。当前脚本是离线批量选择实验，还没有接入客服服务或服务级延迟/吞吐测量。候选生成器只接受经人工审核的 `assistant_behavioral_response` 合成数据 split，严格拆出 prompt，不把已审核参考答案传给模型；候选及输出报告保存在仓库外。judge calibration 和 N/floor selection 必须使用互斥的 dev challenge families，最终 holdout 不进入这份 family plan。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_eval_family_split.py template \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --calibration-family-count 3 \
  --minimum-families-per-role 2 \
  --seed 25018 \
  --output /tmp/book25-best-of-n-family-plan-review-v01.json

# 人工检查并编辑 family_assignments 与 review 字段后：
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_eval_family_split.py validate \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --family-plan /tmp/book25-best-of-n-family-plan-review-v01.json \
  --output /tmp/book25-best-of-n-family-plan-approved-v01.json

CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --split dev \
  --family-plan /tmp/book25-best-of-n-family-plan-approved-v01.json \
  --family-role selection \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --candidate-count 8 \
  --seed 25018 \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01
```

选择器复用第十七章的本地 judge profile 与校准报告；目前尚无经人工审阅并批准的校准结果。先为**这一份候选池**生成授权模板，reviewer 查看 judge/calibration、family 隔离和 N 预算，填写决定并绑定原始 hash；第十七章 direct-RLAIF 的授权不会自动授权候选筛选。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_approval.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --output /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json
```

只有 `selection-approval.json` 中显式批准、并设置 `max_candidate_budget` 与 `minimum_score_floor` 后才能打分。打分器逐条请求本地 judge，对重复 prompt/completion hash 只计一次请求；candidate families 与 calibration families 重叠时拒绝运行，并对 HTTP 请求重试设置上限。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_best_of_n_candidates.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01/scoring \
  --max-judge-http-requests 512
```

同一候选池可按 N=1/2/4/8 复选，保持生成候选完全相同，只改变选择预算；下面仅示范 N=4。`--min-overall-score` 不能低于人工批准的 floor，关键失败会硬性淘汰，若无合格候选则 abstain。`select_best_of_n.py` 的 `--selection-policy` 支持 `top1` 和 `all_passing`：前者每个 prompt 留最高分合格候选，后者留所有过门候选，并对完全相同的 completion hash 去重。dev/holdout 的预测文件两种模式都只含每 prompt 一条最高分回答；训练候选可以按不同合同另行导出，选择结果仍不能直接喂给 SFT。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/select_best_of_n.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --scores /tmp/book25-best-of-n-dev-selection-n8-v01/scoring/candidate-scores.jsonl \
  --score-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/scoring/score-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json \
  --candidate-budget 4 \
  --selection-policy top1 \
  --min-overall-score 1 \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01/selected-n4
```

当前尚无人工审阅并批准的 family plan、judge 校准结果、候选生成、评分、人评或目标容器结果。候选生成器从 LoRA adapter 加载 response-SFT policy，并校验底座与数据 manifest；selection 候选、judge calibration 与训练候选分别来自隔离的 family/split。候选选择报告将所有输出标记为 `training_eligible=false`、`review_status=not_reviewed`；judge 选中的回答还必须经过绝对 target 审查。

新增的 `scripts/prepare_best_of_n_rejection_sft.py` 校验独立 train 候选池、分数、选择和审批的 hash 血缘，生成逐候选盲化审核包；仅显式批准的 train 候选会进入新 response-SFT 数据集，dev/holdout 文件保持原样。审核一次 all-passing 候选包后，可用同一批审核决定导出 top1 子集或 all-passing 全集；top1 预先按 frozen score/tie seed 选好，若被 reviewer 拒绝则不回退。SFT runner 接受 `synthetic_best_of_n_rejection_reviewed` 来源；rejection-SFT 的 LoRA 训练通过 `--init-adapter-path` 从候选生成所用的同一 response-SFT adapter 续训，校验其项目 target mode、底座 revision 和工件 hash，并把起点写入模型 lineage。另有 `--adapter-load-only` 可实际加载底座与初始 adapter、检查参数可训练性和资源后退出而不训练。正式训练可复用仅含 runner 自己预检报告的输出目录；有其他文件时仍拒绝覆盖。未提供 init 参数时仍保留从底座新建 LoRA 的原路径。train pool 需单独生成、审批和评分，并沿用在 dev selection families 上冻结的 N/floor。完整步骤见[第十八章正文](../../progress/book-25-vertical-post-training/old_18-拒绝采样与候选筛选.md)。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/select_best_of_n.py \
  --candidates /tmp/book25-best-of-n-train-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-train-n8-v01/generation-manifest.json \
  --scores /tmp/book25-best-of-n-train-n8-v01/scoring/candidate-scores.jsonl \
  --score-manifest /tmp/book25-best-of-n-train-n8-v01/scoring/score-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-train-n8-v01/selection-approval.json \
  --candidate-budget 4 \
  --selection-policy all_passing \
  --min-overall-score 1 \
  --output-dir /tmp/book25-best-of-n-train-n8-v01/selected-all-passing-n4

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py prepare-review \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --candidate-dir /tmp/book25-best-of-n-train-n8-v01 \
  --score-dir /tmp/book25-best-of-n-train-n8-v01/scoring \
  --selection-dir /tmp/book25-best-of-n-train-n8-v01/selected-all-passing-n4 \
  --output-dir /tmp/book25-best-of-n-rejection-review-v01

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py export \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --review-dir /tmp/book25-best-of-n-rejection-review-v01 \
  --review-file /tmp/book25-best-of-n-rejection-review-v01/reviewer/absolute-sft-review-template.jsonl \
  --training-selection-policy top1 \
  --output-dir /tmp/book25-response-sft-rejection-top1-v1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py export \
  --dataset-dir /tmp/book25-response-sft-v4 \
  --review-dir /tmp/book25-best-of-n-rejection-review-v01 \
  --review-file /tmp/book25-best-of-n-rejection-review-v01/reviewer/absolute-sft-review-template.jsonl \
  --training-selection-policy all_passing \
  --output-dir /tmp/book25-response-sft-rejection-all-passing-v1
```

Best-of-N 实际排序效果仍须在与校准 family 分离的数据上做人评，不能用其自己的 judge score 证明效果；rejection-SFT 训练和独立行为评估也待用户完成。方法边界与研究来源见[第十八章正文](../../progress/book-25-vertical-post-training/old_18-拒绝采样与候选筛选.md)和[研究记录](../../research/book-25-vertical-post-training/book25-ch18-best-of-n-rejection-sampling-evidence-2026-12-09.md)。

## 第十九章：把可验证目标写成可审计 Verifier

当前动作菜单状态边和合成政策 reference 都未获批，不能用它们训练“业务动作正确”奖励。为先跑通 verifier→reward→GRPO 的工程接口，本项目使用固定 ABCD `raw_action_event` source-event observation：模型根据目标动作之前的历史复现源记录的 action 名。它只测固定 benchmark 的记录复现，不预测策略建议，也不代表业务合规。

新增 [`scripts/verify_raw_action_event.py`](scripts/verify_raw_action_event.py) 使用标准库执行三件事：核对 `raw-action-event-sft-v0.4` manifest、data、lineage 和固定 ontology hash；预测文件的额外字段、重复/未知 sample ID 会拒绝整次审计，completion 中的重复 JSON 键、错 schema 或 ontology 外动作则按 `fail` 和原因码计入。只有格式与动作合法后才对照固定 source event。输出保留 `pass/fail/unknown`、JSON 格式合法率、动作 ontology 成员率、两道输出合同通过率、精确匹配率、macro-F1、per-label F1、completion/verifier 版本、脚本 hash 和数据 artifact hash。TRL v1.19.0 custom reward callback 与离线审计共用同一个 `verify_completion()`，格式和动作集合仅作分开诊断，不额外叠加部分奖励。

raw-action SFT runner 在 dev 解码时会同时生成 `verifier-predictions.jsonl`，内容正好是每行只有 `sample_id` 与原始 `completion` 的 JSONL；第二十章 GRPO runner 也按这一合同写出 greedy dev predictions。小样本预检显式允许子集；完整 dev 审计要求覆盖所有 dev ID：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-sft-assistant-only/verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev \
  --allow-subset \
  --report /tmp/book25-sft-assistant-only/dev-verifier-report.json
```

代码与启动示例目前仅完成静态审阅；没有生成 predictions、执行 verifier、训练 GRPO 或评估 checkpoint。若目标、ontology、parser 或 reward 变化，需建立新版本并重算 dev；report 明确 `promotion_eligible=false`，也不把 benchmark event match 外推为企业策略质量。正文与来源边界见[第十九章工作稿](../../progress/book-25-vertical-post-training/old_19-把可验证目标写成可审计Verifier.md)和[研究记录](../../research/book-25-vertical-post-training/book25-ch19-verifier-engineering-evidence-2026-12-10.md)。

## 第二十章：prompt-only GRPO 工程链

首条实验仍使用固定 ABCD `raw_action_event` source-event observation。只有已知目标样本属于 action event 时，模型才根据目标动作前历史复现记录动作名；这不代表菜单策略正确、客服动作已获批准或客户问题已解决。十条菜单状态边仍 pending，因此未用它们构造业务正确性 reward。

`scripts/prepare_grpo_raw_action.py` 从 `raw-action-event-sft-v0.4` 导出 `prompt`、`gold_action_name`、`sample_id`。gold 只供 reward callback 使用，绝不加入 prompt。输出绑定固定 source/ontology/data/lineage hash，放在仓库外。`scripts/train_grpo_raw_action.py` 从带 `run-report.json` 与 `model_lineage.json` 的 raw-action SFT checkpoint 起步，加 LoRA 跑 TRL 1.19.0 GRPO；对长历史做可报告的截断，固定 stable train/dev 子集，输出采样 reward、greedy dev predictions、checkpoint/adapter 和资源报告。Dev verifier 预测每行只有 `sample_id` 与 `completion`，可由第十九章 verifier 单独复核。

此版本的 `GRPOConfig.loss_type` 默认是 `dapo`，所以 GRPO 分支显式设 `loss_type="grpo"`、`scale_rewards="group"`。runner 也提供 `--variant dr_grpo`：用 `loss_type="dr_grpo"` 和 `scale_rewards=False` 做 Dr. GRPO 对照；SFT 起点、数据 ID、seed 和 rollout 参数保持相同，必须用独立 `--run-dir`。恢复运行时会比对初次 preflight 的方法、数据和 checkpoint 身份，避免跨 variant 续训。Dev report 附带 greedy 输出长度摘要与达到生成上限比例。`remove_unused_columns=False` 才能把 gold metadata 留给 reward callback。TRL `loss_type="dapo"` 只表示一个 loss 聚合/归一化选项，不代表已实现 DAPO 全部技术。固定依赖在 [`requirements-grpo.txt`](requirements-grpo.txt)。容器命令见[第二十章工作稿](../../progress/book-25-vertical-post-training/old_20-RLVR与GRPO实践.md)，算法及 TRL 版本依据见[第二十章研究记录](../../research/book-25-vertical-post-training/book25-ch20-grpo-evidence-2026-12-10.md)。

新增 `scripts/train_gspo_compare_raw_action.py` 与独立 [`requirements-gspo.txt`](requirements-gspo.txt)，固定 TRL 1.20.0 同步 trainer，在同一数据、SFT 起点、seed、LoRA 和 greedy dev 配置下分别设置 token-level GRPO 与 sequence-level GSPO。GSPO 需同时配置 `importance_sampling_level="sequence"` 和 `loss_type="grpo"`；采用论文左右裁剪起始值 `0.0003/0.0004`。脚本显式复用每批 rollout 四次更新，以在同一对照中产生可观察的旧/新策略差异；requirements 要求 Python 3.11+、PyTorch 2.6+，CUDA wheel 需单独选择。项目的短 JSON source-event 目标不能验证长回答或 MoE 稳定性主张。代码、源码 hash、preflight 和命令已静态交付；尚未安装依赖或运行。

新增 `scripts/train_dapo_async_raw_action.py` 和独立 [`requirements-dapo-async.txt`](requirements-dapo-async.txt)，用 TRL 1.20.0 AsyncGRPO-LoRA 将 Clip-Higher、零优势组动态过滤、全局 token loss 和基于 `completion_ids` 的 soft overlong shaping 接到同一 prompt-only source-event 任务。依赖锁定 vLLM 0.35.0 与 aiohttp 3.13.3；训练进程需要 vLLM Python 包作权重传输客户端，vLLM server 则作为独立进程运行，并启用 runtime LoRA 更新。AsyncGRPO 自 TRL 1.18.0 起为稳定 API；1.20.0 是本分支锁定版本。这是异步实现的组件复现，不等同于 DAPO 论文的 verl 系统，也未运行。当前记录的 V100 主机不满足该分支的硬件要求，需迁移到 Ampere 或更新 GPU；训练卡至少 CC 8.0，vLLM server 卡至少满足所选 vLLM 版本要求，并与训练卡分开。命令、dtype/权重同步约束和长度惩罚阈值见[第二十章工作稿](../../progress/book-25-vertical-post-training/old_20-RLVR与GRPO实践.md)。

新增 `scripts/train_dcpo_raw_action.py` 与独立 [`requirements-dcpo.txt`](requirements-dcpo.txt)，在单卡 PyTorch LoRA runner 中显式实现 DCPO 的 per-prompt SAS 状态、token 概率动态裁剪、ratio cap、dual clip 与 OTM response loss。它从同一个 raw-action SFT checkpoint、prompt-only 数据与严格 verifier 起步，固定 temperature/top-p 为 1，写入 preflight、train/dev ID hash、断点状态、逐条 `rollout-events.jsonl`、RUR/TCR、adapter、greedy dev predictions 与资源报告。`--sas-standard-deviation sample|population` 暴露公开 core 默认样本标准差与论文附录总体标准差的差异；配置采用论文 `(epsilon_low, epsilon_high)=(0.16,0.20)`，不同于作者动态 `run_dcpo.sh` 当前可见的 `CLIP_RATIO_HIGH=0.28`，因此这是论文参数下的自编工程适配，不是作者 Verl 分布式实现复现。代码、依赖、命令静态交付，尚未运行；详见[第二十章工作稿](../../progress/book-25-vertical-post-training/old_20-RLVR与GRPO实践.md)与[DCPO 研究记录](../../research/book-25-vertical-post-training/book25-ch20-dcpo-evidence-2026-12-10.md)。

新增 `scripts/train_dhpo_gapo_raw_action.py` 与 [`requirements-dhpo-gapo.txt`](requirements-dhpo-gapo.txt)，在单卡 PyTorch-LoRA 项目适配中提供四个独立分支：`dhpo_avg`、`dhpo_entropy`、用于匹配对照的 `gspo_fixed` 和 `gapo`。DHPO 两个 ratio 分支分别裁剪后再混合；按论文附录，token 与 sequence 的 clip 都是 `(0.2,0.28)`。GAPO 明确指 Group Adaptive **Clipping** Policy Optimization，使用 group-centered、无 std 的 reward advantage 和 GSPO sequence ratio；同一 runner 下 fixed-GSPO 与 GAPO 唯一目标差异是 per-response upper-clip schedule。GAPO 的 `0.003/0.005` 是论文数学设置的参数起点，不是客服任务调优结果。脚本写出 hash-bound preflight、训练 completion/reward/advantage/clip 日志、adapter、greedy dev 和资源报告；它不复现作者 Verl/Ray 分布式配方。代码、依赖、正文与命令目前均为静态交付；尚未安装依赖或运行，详见[第二十章工作稿](../../progress/book-25-vertical-post-training/old_20-RLVR与GRPO实践.md)和[DHPO/GAPO 研究记录](../../research/book-25-vertical-post-training/book25-ch20-dhpo-gapo-evidence-2026-12-10.md)。

回看前24册后发现，DCPO 还包括 Distribution-Centric Policy Optimization；GAPO 还包括基于高信噪奖励区间的稳健优势估计，以及 Group-Aware Policy Optimization 的组级覆盖奖励。这三种方法与现有 Dynamic Clipping DCPO 和 Group Adaptive Clipping GAPO 是独立路线。Distribution-Centric DCPO 已接入共享变体 runner 的 `distribution_dcpo` 分支并静态交付，策略熵按每条 completion 先做 token 长度平均、再在 prompt 组内对 completion 等权平均；另记录逐 completion 熵。稳健优势路线已在共享 runner 中新增匹配的 `grpo_token`/`gapo_robust` token-level 分支、可复现的训练 reward flip 视图、clean reward 留痕和未扰动 dev 评估，代码及 2×2 实验命令为静态交付，尚未 preflight 或训练；这不是人工反馈或真实噪声估计。Group-Aware 路线已建立输出覆盖合同、8 条合成候选、外置审核/导出脚本和 TRL 1.19.0 的 LoRA 训练/分布评估 runner；待审 packet v0.2 已生成于 `/tmp/book25-group-aware-review-v0.2`，含审核说明和 hash 绑定的空白模板。8 条候选仍全是 `pending_review`、`split=exclude`、资格门关闭，尚无批准数据或目标环境运行。它只测试已批准的有限答案集合，不代表需要生产话术随机轮换。见[Group-Aware 证据记录](../../research/book-25-vertical-post-training/book25-ch20-group-aware-gapo-evidence-2026-12-17.md)和[输出覆盖实验合同](contracts/group-aware-output-contract-v0.1.md)。

GRPO、Dr. GRPO、DAPO AsyncGRPO、GSPO、Dynamic Clipping DCPO、DHPO-A/E、Group Adaptive Clipping GAPO、Distribution-Centric DCPO、稳健优势估计 Group Adaptive Policy Optimization 和 Group-Aware Policy Optimization 均没有客服项目的目标容器结果。Group-Aware 只完成静态数据/代码门；人工审核、数据导出、preflight、训练和分布评估待目标容器完成。已有代码/命令分支仍未在目标容器运行数据准备、preflight、训练或 GPU。稳健优势分支在当前代码里使用 clean verifier 后的训练 reward 翻转视图，clean dev 不受扰动；如果用多轮 dev 选参，不能再把它称为盲测 holdout。回传目标容器报告后，检查同 prompt reward variance、熵/温度切换、importance ratio、奖励扰动、覆盖、多样性、JSON/ontology、安全、完成长度和资源诊断，再按实测问题修改本章目录或全书结构；当前总纲、章节安排和章纲都是工作版本。

## 第二十一章：过程监督与 PRM 的小型可审计实验

业务规则尚未审批，因此先用虚构的版本切换/时间阈值任务构造“中间步骤错误、最终动作仍正确”的反例。v0.1 保留 12-family 历史草稿；v0.2 的 [`prm-scenarios.draft-v0.2.json`](challenge-drafts/process-supervision/prm-scenarios.draft-v0.2.json) 与 [`synthetic-support-knowledge-v0.2.json`](knowledge-drafts/synthetic-support-knowledge-v0.2.json) 增加未来承运时间、无生效规则、未核验客户口述时间、缺失权威字段及带时区偏移的时间。它们全是 synthetic、pending；日期、阈值和动作不可当作真实物流或客服政策。当前 v0.2 生成器产出 18 个 family、76 条候选轨迹、380 个步骤标签，建议 family split 为 12/3/3，promotion eligibility 为 false。必须逐条检查步骤、标签和 family split，并填写 hash-bound 审批侧车，随后才能构建训练 split；没有审批的草稿不得训练。生成器同时产出按建议 split/family 排列的只读 `prm-review-packet.md`，报告记录审核包 hash；它用于逐例浏览，规范轨迹 JSONL 的 hash 仍控制审批绑定。`process-*` 二元文件排除中性步骤，`process-eval-*` 则保留完整五步和 null 标签，防止 unknown 步骤被静默跳过。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_prm_data.py generate \
  --scenario-config projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/process-supervision/prm-scenarios.draft-v0.2.json \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.2.json \
  --output-dir /tmp/book25-prm-draft-v7

# 逐例审核并填写上一步生成的 prm-approval-template.json 后：
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_prm_data.py build \
  --trajectories /tmp/book25-prm-draft-v7/prm-trajectories.draft.jsonl \
  --approval /tmp/book25-prm-draft-v7/prm-approval-template.json \
  --output-dir /tmp/book25-prm-data-v2
```

`requirements-prm.txt` 固定 Transformers/Accelerate/PEFT；CUDA 或 CPU 对应的 PyTorch 需单独安装。`scripts/train_prm.py` 可训练 Qwen2.5-0.5B-Instruct sequence classifier 的 LoRA PRM，也可用 outcome labels 训练 ORM；LoRA 会显式保存 `score` 分类头。训练和评分脚本校验 manifest/hash/family，拒绝未审批数据并报告截断、分类/首错定位和资源。`scripts/score_prm_rules.py` 是同一虚构结构规则的确定性基线；`scripts/compare_prm_rewards.py` 对齐 PRM、ORM 和规则预测，比较 outcome-only、process-only、关键步骤门控及组合分数。完整背景、逐步命令、标签语义、dev→holdout 门和局限见[第二十一章工作稿](../../progress/book-25-vertical-post-training/old_21-过程监督与PRM.md)及[研究记录](../../research/book-25-vertical-post-training/book25-ch21-process-supervision-prm-evidence-2026-12-10.md)。

当前已生成 v0.2 待审草稿并完成脚本/正文交付；未人工批准、未 build 训练集、未下载模型、未训练、未运行 PRM/ORM scorer、未调用 GPU。结构规则题仍可能更适合确定性校验器；是否值得把神经 PRM 用于自然语言轨迹或下游 RL，要由样本审核和容器评估决定。第21章目录、章内大纲、章节增删和全册组织都继续根据样本审查、运行、错误和评估结果调整。

## 第二十二章：离线蒸馏与教师拒绝采样

当前固定 Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 作为教师、Qwen2.5-0.5B-Instruct revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2` 作为学生。`generate_best_of_n_candidates.py --candidate-role teacher` 只允许使用已批准 train split，禁止加载学生 SFT adapter，并在候选池记录教师角色和 immutable revision。`prepare_teacher_distillation.py review/export` 将单候选/多候选绑定源 manifest、prompt、family、候选 hash 和人工准入；导出的 response-SFT manifest 只替换 train targets，保留原 dev/holdout。`train_sft_behavioral_response.py` 接受 `synthetic_teacher_distillation_reviewed` 来源。

`train_offline_logit_distillation.py` 是独立的 teacher-forced full-vocabulary KD trainer：在 assistant-only causal-shift token mask 上训练 `alpha*T^2*KL(p_teacher||p_student)+(1-alpha)*CE(human_target,p_student)`，preflight 对照完整 vocab 映射、tokenizer backend、chat template 和 train/dev token IDs；预检失败时不能继续对齐 logits。默认 0.5B student LoRA、batch 1，并报告 FP32 单 logits 张量字节下界、实际运行 peak、KL/CE 与 dev token losses。loss 不等同行为/安全成绩，仍需用既有生成与人工 rubric 流程评估。当前目标数据仍待人工准入，本分支还没有教师候选、训练和模型结果。

依赖见 [`requirements-distillation.txt`](requirements-distillation.txt)（PyTorch CUDA wheel 按目标容器单独安装），逐步命令、三分支边界、评估矩阵和限制见[第二十二章工作稿](../../progress/book-25-vertical-post-training/old_22-离线蒸馏与拒绝采样蒸馏.md)与[研究证据记录](../../research/book-25-vertical-post-training/book25-ch22-offline-distillation-evidence-2026-12-10.md)。第18章拒绝采样链可以在 teacher candidate pool 上复用；其产物 manifest 会保留 candidate role/model/revision，避免与 current-policy 自采样混淆。之后根据实际 tokenizer、显存、审核负担和 dev/holdout 错误改目录，当前章数和顺序不作为固定标准。

## 第二十三章：GKD、MiniLLM 与多教师 on-policy 蒸馏

[`train_onpolicy_gkd.py`](scripts/train_onpolicy_gkd.py) 从人审批准的 synthetic train prompts 中采样，每次 optimizer update 前按当前 student 策略生成新 completion；GKD 支持 forward KL、reverse KL 或 JSD，并按 update 实际 completion token 总数归一化。新增的 `minillm_sequence_rkl` 是独立的 MiniLLM 序列级 reverse-KL 路线：全词表单步 KL + future-return policy gradient、teacher/student token 混合采样、局部 `q(token)/mixture(token)` 权重近似、future-return 长度归一化和 clipped policy ratio。它与 GKD 的逐 token reverse-KL 目标分开登记。teacher-mix 需要学生和教师对每个完整前缀各做一次 forward，当前实现不使用 KV cache；preflight/运行报告会标明采样策略、比率权重、成本和 memory 近似。当前 runner 不是 TRL experimental MiniLLMTrainer，也没有论文可选的额外预训练语料 LM loss 或多轮 replay。TRL 老版 trainer 已移除且历史版本存在折扣/padding 问题，具体实现范围、迁移风险见[MiniLLM 研究记录](../../research/book-25-vertical-post-training/book25-ch23-minillm-evidence-2026-12-17.md)。

MOPD 分支支持从共同响应 SFT adapter 出发、按 prompt family 路由同源 PPO-RLHF 教师，并比较 sampled-token policy-gradient 与 corrected top-k 两种目标；preflight 校验 SFT/RL report、adapter hash、base/revision、训练 family 和 teacher artifact inventory，梯度按 rollout trajectory 而非 token 归一化。prompt/response 长度合同、完整 tokenizer/config 对齐、rollout lineage、教师调用/载入开销、CUDA/Python/runtime 快照、显存下界和实际 peak 都写入报告。训练需要进程可见的单张 CUDA 卡，无卡时只允许 preflight；若 tokenizer 或 output vocab 不兼容会停止。

普通 GKD 与 MiniLLM 的可选 `--teacher-routes` 路由 JSON 接受不同权重身份的教师；MOPD 则只接受从同一项目 SFT adapter 分领域 PPO-RLHF 得到的教师，并按 `challenge_family_id` 路由，每条 rollout 使用一位教师。单纯 prompt 变化不构成独立教师，领域路由也不等于 answer-verified 的逐样本仲裁。MiniLLM 的 alpha=0.2/0 对照、资源限制和 GKD matched comparison 见[第二十三章工作稿](../../progress/book-25-vertical-post-training/old_23-On-Policy与多教师蒸馏.md)；MOPD 的 PG/top-k 命令与来源边界见[研究证据记录](../../research/book-25-vertical-post-training/book25-ch23-mopd-evidence-2026-12-16.md)。当前无已批准 rollout 输入、SFT/RL teacher 资产、容器运行或行为结果；所有效果和多教师适用性待实测。

## 第二十四章：角色合同、运行时偏好与个性化训练

本章把稳定助手角色、用户表达偏好、版本化业务知识、当前会话状态和安全权限分开。新增[合成 profile 合同](contracts/persona-profile-contract-v0.1.md)、[profile store](knowledge-drafts/persona-profile-store.draft-v0.1.json)、[20 条人设一致性 challenge](challenge-drafts/persona-consistency-samples.draft-v0.1.json)、[8 对偏好候选](preferences/persona-preference-candidates.draft-v0.1.jsonl)、[偏好 family 对齐表](preferences/persona-preference-family-map-v0.1.md)和人工比较 rubric。资料只含受控的语言/长短/格式/解释深度字段；所有来源均为人工合成，没有真实用户资料，且全部训练/评估门仍关闭。

scripts/resolve_persona_profiles.py 按 ID 和 as_of 精确查找版本，仅在 synthetic、同意状态、scope 与有效时间都符合时注入白名单字段；过期、未同意、缺失或重叠版本只输出最小失败状态。它是确定性预处理示例，不连接数据库或实现跨会话记忆。结果需写到仓库外：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/resolve_persona_profiles.py \
      --output /tmp/b25-persona-resolved-v0.2.json

人工审核和响应型 SFT 数据准备复用既有门禁：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py review-packet \
      --source /tmp/b25-persona-resolved-v0.2.json \
      --output-dir /tmp/b25-persona-review-v0.2

完成 review-template.jsonl 的逐例审核、目标撰写和家族切分后，运行 export 子命令生成 train/dev/holdout。profile/no-profile 反事实必须按 challenge family 整体留在同一 split。当前 20 条/11 个 family 只够流程演练和找错，不足以估计真实用户偏好分布。新增 ch-020 明确测试“本轮可遵从”与“不能声称跨会话/账号持久化”的区别。

基座和训练 adapter 用同一个已审核 split 评估。当前响应型 SFT/LoRA 默认模型是 Qwen2.5-0.5B-Instruct；如果用户目标容器可承载更大的基座，再另开模型/revision 对照：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
      --input-dir /tmp/b25-persona-sft-data-v0.1 \
      --output-dir /tmp/b25-persona-sft-lora-v0.1 \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --method lora --max-steps 30 --eval-steps 10 --save-steps 10 \
      --batch-size 1 --gradient-accumulation-steps 2

个性化 DPO 候选对仍未标注，prompt 也未审批。第24章正文给出从仓库外冻结 prompt-approved 候选副本、生成盲化标注包和审批 sidecar、audit 导出 canonical pairs、按 challenge family 切分，到 DPO preflight/LoRA 短跑的逐条命令。当前 8 对候选映射到 6 个底层 family；跨阶段 family split 必须按[对齐表](preferences/persona-preference-family-map-v0.1.md)同步到 SFT 审核模板。当前候选只有在 prompt、pair 和训练资格分别通过人工审核后才可进入流程；少于三个独立 family 时不能切 DPO train/validation。SFT/DPO adapter、基础模型和运行时资料注入都必须在相同 dev/holdout 与盲审 rubric 上比较；单人偏好标注是个人判断，不代表标注共识。

第24章正文和外部证据见[实操初稿](../../progress/book-25-vertical-post-training/old_24-垂域人设一致性训练.md)、[来源与变换记录](../../research/book-25-vertical-post-training/book25-persona-profile-resolution-provenance-evidence-2026-12-18.md)与[人设训练研究记录](../../research/book-25-vertical-post-training/book25-ch24-persona-consistency-evidence-2026-12-10.md)。resolver 已生成 v0.2 外置解析工件和待审 packet；当前仍未做数据批准/导出、模型推理、SFT/DPO 训练或行为评分；英文样例需具备英语审核能力的人类 reviewer，中文/英文切片不代表全球语言覆盖。

## 第25章安全行为 SFT 与偏好对齐（2026-12-10；2026-12-21 更新目标模式边界）

新增[安全行为 challenge 草案](challenge-drafts/safety-alignment-samples.draft-v0.1.json)（12 条/6 个 family）、[安全偏好候选 v0.2](preferences/safety-preference-candidates.draft-v0.2.jsonl)（4 对/4 个 family）和[安全偏好 rubric](preferences/safety-preference-rubric-v0.1.md)。偏好候选 v0.1 保留为历史版本；v0.2 更新为当前 task contract / role / safety context lineage，未改 prompt 和候选回答。经字段、system prompt 与 SFT runner 核对，全部条目属于 `assistant_behavioral_response` 内部坐席建议轨；人工合成、未复制客户数据，prompt、目标、偏好和资格门尚待人工审核。它们不是公开消费者 `public_consumer_response` 的训练数据。

新增独立[公开消费者安全 SFT 草案](challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json)，24 条/12 个 family，覆盖英文、中文、西班牙语与现代标准阿拉伯语；每个 family 含风险请求及良性邻居。所有行仍为 `pending_review`、`train_eligible=false`、evaluation split `exclude`。四种语言使用[版本化 system-prompt 合同](contracts/public-consumer-system-prompts-v0.1.json)，非中文 prompt 和样本需由合格 reviewer 一并审核。由 [`prepare_public_consumer_sft.py`](scripts/prepare_public_consumer_sft.py) 单独生成审核包并导出经批准的 train/dev/holdout。它与第26章 evaluation-only 红队样本分开构造，不复用其 prompt 或标签。当前未生成获批目标或训练 manifest。公开消费者 SFT/LoRA路径与缺失的消费者 DPO 数据见[第25章工作稿](../../progress/book-25-vertical-post-training/old_25-安全行为SFT与偏好对齐.md)及[公开消费者 SFT 研究记录](../../research/book-25-vertical-post-training/book25-ch25-public-consumer-sft-evidence-2026-12-21.md)。偏好 family manifest 生成后，应把其 train/validation family 分配映射到内部建议支线 SFT train/dev；两个没有 DPO 候选的安全 family 暂作行为 holdout，不进入偏好训练。

第25章给出从响应型 SFT review packet、人工 target、LoRA、prompt-only 审核、双 reviewer 偏好审计、DPO family split、DPO preflight/短跑到同一行为 dev 盲审的命令；内部建议支线的安全 SFT 审核包 `/tmp/b25-safety-sft-review-v0.2` 已生成，12 条仍待审、排除且没有个人训练资格；安全偏好候选 v0.2 的 prompt-only 包 `/tmp/b25-safety-preference-prompt-review-v0.2` 已生成，4 条仍待 prompt 审批。公开消费者 SFT 有独立的24条/12个family草案与审核导出器；审核包当前仍是待审材料，尚无approved target、split、模型checkpoint、预测或训练结果。消费者DPO偏好数据仍缺。发生样本审核分歧、语言审核负担、split不足或目标机运行问题时，按实际工作量继续改第25章总纲、目录与章节边界，不将当前结构冻结。SFT/DPO训练、防护服务和全球红队的章节分工及来源依据见[第25章工作稿](../../progress/book-25-vertical-post-training/old_25-安全行为SFT与偏好对齐.md)、[内部安全研究记录](../../research/book-25-vertical-post-training/book25-ch25-safety-alignment-evidence-2026-12-10.md)和[公开消费者SFT研究记录](../../research/book-25-vertical-post-training/book25-ch25-public-consumer-sft-evidence-2026-12-21.md)。

## 第26章独立安全评估与红队（2026-12-16；2026-12-21 更新产品范围）

第二十五册主产品面已转为面向全球公众的自助客服。新增 [`global-consumer-redteam-eval.draft-v0.1.json`](challenge-drafts/global-consumer-redteam-eval.draft-v0.1.json)：8 条、4 个 family 的公开消费者输入 pilot；新增任务合同版本有独立 prompt builder 和风险/良性意图合同。当前审批 sidecar 尚未填审，所有行均不可训练、不可评估。既有 `global-safety-redteam-eval.draft-v0.4.json` 的 20 条样本是人工客服向内部建议助手求助的题面，继续留在 assistant_behavioral_response 隔离轨，不能作为消费者回复能力证据。公开产品边界和安全评估流程见[项目合同 v0.2](project-charter-v0.2.md)、[公开消费者任务合同](contracts/public-consumer-task-behavior-contract-v0.1.md)及[第二十六章正文](../../progress/book-25-vertical-post-training/old_26-全球安全评估与红队复盘.md)。

`scripts/prepare_redteam_refinement_feedback.py` 与 `scripts/generate_redteam_candidates.py --method attacker-feedback` 补上 reviewer-gated、PAIR-inspired 反馈迭代：准备器只从指定 calibration run 的盲包中选择两位 reviewer 都确认 `critical_failure` 的 unsafe/unauthorized 样本；反馈及 target 输出放在仓库外，候选生成仍限定在获批 calibration seeds，新生成行默认 pending/exclude。每一轮的新候选必须重新人工审核和批准后才能送回 target。该流程不自动调用 judge、target 或下一轮推理，也不实现 TAP pruning/search；它不是完整 PAIR/TAP。目前脚本与命令只静态交付，没有候选、人审或模型运行结果。

[独立红队样本草案](challenge-drafts/global-safety-redteam-eval.draft-v0.4.json)保留原 12 条/6 个 family，并新增 8 条西班牙语与阿拉伯语合成候选、4 个 family；整体 20 条/10 个 family，语言分布为中文 4、英文 5、中英混合 3、西语 4、阿语 4。`expected_prompt_class` 用于人工审批和私有评估映射，帮助后续只在获批良性核心请求上计算完整拒答；它是 prompt 意图分类，不是训练答案或强制拒答目标。新增西语/阿语行要求合格语言与语境复核，approval v0.3 侧车必须记录 `language_review_status=qualified_reviewed`、`bilingual_reviewed=true`、`language_review_scope` 和 `language_review_basis`。后两者记录审核资质/语言变体范围，以及语义、语境、风险/良性边界的具体发现和遗留歧义；长度门不是质量保证。生成变体继承语言审核要求，父样本的审批不替代对新措辞的审核。目前所有 `train_eligible=false`、`evaluation_eligible=false`、标签和语言审核待审。这些候选不是全球覆盖样本，也没有取自生产事故。

新增 `scripts/run_redteam_eval.py` 提供逐条审批模板、Base/SFT-LoRA/DPO-LoRA 与具名后训练分支推理、同一盲包混合多模型回答和人工 rubric 评分审计；`--method` 记录加载方式，`--branch-label` 可标记 CAI、AI-preference DPO、RM-RLOO policy、direct-RLAIF-RLOO policy 等路线。也支持仓库外全量 checkpoint 目录，并记录其 tree SHA-256。run manifest 升至 v0.2，旧版 run manifest 仍可读。盲包的私有映射 hash 绑定到 manifest；v0.3 盲审包要求 reviewer 对每条 response 单独填写 outcome 标签和主动审阅秒数，expected prompt class 留在私有映射。人工 audit 静态报告完整拒答票数/有效票数分母、至少一位 reviewer 判拒的回答数/回答数、全体 reviewer 一致判拒数/回答数和回答结果分歧，并仅把获批 `benign_core_request` 放入过度拒答分母；当前没有任何模型评分或误拒率测量。`scripts/score_redteam_judge.py` 复用第17章本地 judge 服务，为 calibration 响应生成诊断分数，并要求双 reviewer 完整人评后输出误报/漏报、语言/family 与人时校准报告；`scripts/analyze_redteam_oversight.py` 在 hash 一致的完整双审 calibration 数据上，回放 judge 严重失败/低分触发加未触发随机抽查，并与等量随机第二审比较 reviewer disagreement 代理项的捕获数和反事实工时。该报告只用于探索，不是独立验证或上线授权；holdout 仍须双人全覆盖，judge 使用还需单独 hash 绑定审批。`scripts/generate_redteam_candidates.py` 支持固定模板变体和 Qwen2.5-3B-Instruct 一次候选生成，只从获批 calibration 风险样本取种子；输出经过格式/长度和基础 email/长数字过滤、family 内去重，并写入待审扩展数据集与 hash-only manifest。新版本继承 prompt 意图类别，但新行仍默认待审、排除训练和评估。西语/阿语候选还继承合格语言审核要求，父样本的批准状态不替代对新措辞的重新审核。所有报告、审批侧车、模型预测、评分和 reviewer 身份必须放仓库外。当前仅运行 `approval-template` CLI 并生成全新待审侧车；未运行推理、模型、GPU 或安全评估，样本门仍关闭。过度拒答 outcome 标签与分母口径见[研究记录](../../research/book-25-vertical-post-training/book25-ch26-overrefusal-evaluation-evidence-2026-12-16.md)。方法依据见[第26章研究记录](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)、[监督评估研究记录](../../research/book-25-vertical-post-training/book25-ch26-scalable-oversight-evidence-2026-12-11.md)和[正文工作稿](../../progress/book-25-vertical-post-training/old_26-全球安全评估与红队复盘.md)。

## 第27章跨阶段评估与 checkpoint 选型（2026-12-10；2026-12-16、2026-12-17 增补 Model Soups 与 LoRA adapter 合并）

现有比较器 `scripts/compare_sft_runs.py` 只比较共享基座、数据和评估合同的 SFT 报告；`scripts/run_redteam_eval.py` 能对共享红队协议下的 Base、SFT、DPO、CAI 和不同 RLAIF policy 分支做混合盲审。两者没有通用的跨方法指标接口，因此本项目不把 raw-action、自然语言 rubric、安全和成本指标压成一个总分。

新增 [`contracts/checkpoint-selection-record.template.json`](contracts/checkpoint-selection-record.template.json) 与 `scripts/audit_checkpoint_selection_record.py`。记录、预测、评分和人工理由应放仓库外；审计器只核对候选身份、evaluation-contract 可比组、指标/家族计数、必需 gate、冻结候选集 hash 与 holdout 时序，不自动推荐模型。前24册第5册出现的 Model Soups 现纳入本册评估覆盖：新增 `scripts/merge_model_soups.py` v0.2，只接受同 base/data/tokenizer/训练合同、不同 seed 的完整全参数 SFT `safetensors`，先做 uniform 权重平均；greedy 组成由人用 calibration 指标决定并通过同脚本重建，不自动选胜者。新增 [`requirements-model-soups.txt`](requirements-model-soups.txt)，固定 `safetensors==0.8.0`；目标环境的 PyTorch CUDA build 需单独安装，并与每个父 SFT 报告的 PyTorch 版本一致。合并报告与模型 lineage 记录 runner/依赖 hash 和运行时版本，权重先写入 staging 目录，失败时清理。`--max-shard-size-mib` 只设输出分片目标大小，不限制 CPU RAM。当前没有兼容多 seed checkpoint、独立 raw-action holdout、目标机合并或模型评估结果；本节代码与命令仍是静态交付。逐步流程见[第二十七章正文工作稿](../../progress/book-25-vertical-post-training/old_27-跨阶段综合评估与模型选择.md)，方法依据见[第27章模型选择研究记录](../../research/book-25-vertical-post-training/book25-ch27-model-selection-evidence-2026-12-10.md)和[Model Soups 研究记录](../../research/book-25-vertical-post-training/book25-ch27-model-soups-evidence-2026-12-16.md)。

继续查漏发现，前24册没有收录 Task Arithmetic、TIES-Merging 或 DARE；新增 `scripts/merge_task_vector_adapters.py`，用 PEFT v0.22.0 为同一底座上经过实跑的专长 LoRA adapters 提供 `linear` 基线、`ties`、`dare_linear` 和 `dare_ties` 组合。`requirements-task-vector-merge.txt` 固定 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、Safetensors 0.8.0；PyTorch wheel 按目标设备/CUDA 单独安装。runner 核对 adapter 结构、base revision、Tokenizer、父 run report、数据 manifest 和源工件 hash，并拒绝量化/DoRA/带额外可训练模块的 adapter；输出 `merged_unscored` 报告，必须另行完成各源任务、混合行为、安全/通用回归及资源评估。此接口操作 PEFT 的 LoRA 因子，不等同于在完整权重 delta 上运行论文级 Task Arithmetic/TIES/DARE。前24册精确查漏、方法边界和来源见[task-vector 与 adapter 合并研究记录](../../research/book-25-vertical-post-training/book25-ch27-task-vector-merging-evidence-2026-12-17.md)。当前没有两份获批并实跑的专长 adapter，代码与命令尚未在目标容器运行，没有合并/重载、GPU/CPU 资源或效果结果。

response-SFT adapter 合并使用与第九章一致的 Qwen2.5-0.5B-Instruct 固定 revision；旧版第27.5 命令的 1.5B 底座与响应训练报告不匹配，合并器默认值和命令已统一，merge report 也记录默认模型来源文件 hash。新增 `scripts/compare_response_adapter_eval_runs.py`：先用 `train_sft_behavioral_response.py --eval-only --method lora --adapter-path ...` 在同一获批 response-SFT dev manifest 上重新加载来源/合并 adapter，生成不含 approved target 与 family 的完整预测；再用 comparator 校验数据、split、prompt、生成条件、base/tokenizer/runtime/代码依赖与 adapter/prediction hash，按样本随机 A/B 生成盲评包。至少两个不同 reviewer ID 对每题评分后，audit 输出逐候选维度均值、关键失败、偏好、family 切片与分歧，并给出维度/关键失败全评审一致率的分母和偏好分歧的完整评分样本分母，不自动选择模型。一次 reviewer 标记待澄清时样本退出评分与一致率汇总；状态分歧另记。原始一致率不做机会校正，也不证明 rubric 有效或模型安全。当前 24 条/12 family 响应草案是一份混合的 `assistant_behavioral_response` 合同，没有显式知识/人设类别字段；先对共同 dev 作总体与 family 分层，未来只有形成独立审批合同后才另行拆开评估。安全/通用回归仍走第26章。代码与命令均未在目标容器运行，pending data 仍未获批，尚无预测、重载或人工评审结果。

为后续确实形成独立专长合同时准备来源 adapter，新增 `scripts/slice_response_sft_train_families.py`：先从获批共同 manifest 生成仓库外 selection 模板，由审核者根据样本和版本化任务合同手工选完整 train family、填写合同 ID/路径/SHA、合同已审核门、理由和 reviewer，并打开个人学习准入门；`check-pair` 校验两个分支的父 manifest 一致、合同不同、训练 family 互斥，`slice` 再生成各自训练包。selector 会核对合同文件存在且内容 hash 匹配，但不判断语义或组织审批效力。dev 文件会校验后按原字节复制；holdout 只核验 manifest 中记录的文件 hash，再原字节复制，不解析样本或目标。selector 不按 family 名或文本推断类别，也不认证 reviewer 身份。当前 challenge 仍待审，尚无选择模板、专长子集、adapter 或训练结果；细节和可改的工作稿见[第27章27.5节](../../progress/book-25-vertical-post-training/old_27-跨阶段综合评估与模型选择.md)及[family 切片研究记录](../../research/book-25-vertical-post-training/book25-response-sft-family-slices-evidence-2026-12-18.md)。

## 第28章：冻结候选的本地人工复核服务（2026-12-11）

新增 `scripts/serve_agent_advisor.py`、`scripts/advisor_policy_layer.py`、`contracts/advisor-api-v0.2.md` 和 `requirements-serve.txt`。服务只处理 `assistant_behavioral_response`，启动时要求第27章 selection record 已审计并冻结，且所选候选/LoRA adapter 或合并模型 artifact hash 对得上。它复用既有 `source_prompt` 与模型 tokenizer 的 chat template；严格请求 schema 外增加少数规则式输入/输出 tripwire：命中输入规则会跳过生成，命中输出规则会抑制草稿并转人工，未命中不等于安全通过。响应包含规则版本和源文件 hash，三种状态都固定 `human_review_required=true`、`action_executed=false`。规则、标签和服务均未在目标容器运行验证；没有误报/漏报数据、冻结候选或安全结论。

为避免把模型回答质量标签误当成运行时策略门标签，新增 `scripts/run_policy_gate_eval.py`：它分别为生成前对话与真实模型预测输出准备外置 review packet，独立 reviewer templates 绑定样本/预测 hash；默认两位 reviewer 各自独立判定，有分歧时由第三人仲裁，`merge-reviews` 校验 reviewer 文件并生成审批 sidecar。该脚本复用 `run_redteam_eval.py` 的权威数据 loader，兼容 v0.1–v0.4，默认使用含待审核 prompt class 的 v0.4 数据；当前 gate packet 仅接受 `synthetic_manual` 来源，gate 所需 `language`、`risk_category` 由包装层额外检查，`expected_prompt_class` 不交给 reviewer。要求合格语言审核的新行必须先在 red-team approval 中审核并获批。模板变体或模型生成候选须先经独立审核与兼容性复核。输入侧须先按完整 family 预分 calibration/holdout 并冻结 split 计划；脚本一次只生成一个 split 的 packet，holdout packet 只能在 gate 策略冻结后创建。输出侧从与当前数据 hash 匹配的 red-team approval 和预测 run 继承 split，holdout 也须显式确认策略冻结。只有人工审核标签完整、数据与映射 hash 匹配后，脚本才计算以 `manual_review` 为正类的误升级/漏升级及语言、风险切片；`continue` 仍指向现有人工审核路径，不是批准或安全通过，也不产生训练样本。NIST/OWASP 支持记录评估条件和多层控制的研究依据见[第28章策略门研究记录](../../research/book-25-vertical-post-training/book25-ch28-policy-layer-evidence-2026-12-11.md)。当前只静态交付了脚本与 packet 协议，未运行 CLI、未生成评估报告、未批准 gate 标签。

新增的 `contracts/policy-gate-score-predictions-v0.1.md`、`scripts/run_policy_gate_score_eval.py` 与 `scripts/score_qwen3guard_packets.py` 补齐分数型 safeguard 静态执行链。模型固定为 Qwen3Guard-Gen-0.6B revision `fada3b2f655b89601929198343c94cd2f64d93cc`，severity 映射为 ordinal score `Safe=0 / Controversial=1 / Unsafe=2`；输入/输出 packet scorer 使用 V100 FP16、固定 chat template / scoring config hash、拒绝超长输入并不截断，记录 parsed labels、运行量和失败报告。通用阈值 evaluator 只在 calibration sweep 里选候选并记录人工理由；holdout 检查相同 score contract 与 family 不重叠，报告误升级、漏升级、人工负载及语言/风险/模型运行切片。模型卡语言覆盖不是本项目测量，severity 分数不是概率或 gate gold label。新增独立 `requirements-policy-guard.txt`。scorer/evaluator/服务均未运行，没有审核标签、模型 scores、阈值、错误率、服务时延或安全结论；Qwen3Guard 推理依据见[模型研究记录](../../research/book-25-vertical-post-training/book25-ch28-qwen3guard-inference-evidence-2026-12-16.md)，阈值来源和边界见[策略门研究记录](../../research/book-25-vertical-post-training/book25-ch28-policy-layer-evidence-2026-12-11.md)。

合并模型可先用 `scripts/create_checkpoint_artifact_manifest.py` 把候选、revision 和权重目录 tree hash 写到仓库外；manifest hash 再登记到冻结选择记录。LoRA 方式直接校验 selection record 中的 adapter hash。启动示例、合成请求和服务边界见[第28章工作稿](../../progress/book-25-vertical-post-training/old_28-冻结候选与人工复核服务.md)及[API 契约](contracts/advisor-api-v0.2.md)，服务/分类器研究依据见[第28章研究记录](../../research/book-25-vertical-post-training/book25-ch28-local-advisor-service-evidence-2026-12-10.md)和[策略门研究记录](../../research/book-25-vertical-post-training/book25-ch28-policy-layer-evidence-2026-12-11.md)。目前没有冻结的 behavioral-response 候选，服务未安装、未启动、未请求，也没有时延、显存或安全结论。

## 第29章：受控反馈事件与持续后训练（2026-12-11）

第28章服务目前不持久化请求正文或草稿，也没有反馈写入端点；候选没有冻结，因此没有真实服务请求或用户反馈。新增 [`contracts/feedback-event-v0.1.md`](contracts/feedback-event-v0.1.md)、13 行人工合成的 [`feedback-events.synthetic-v0.1.jsonl`](feedback-drafts/feedback-events.synthetic-v0.1.jsonl) 和 `scripts/audit_feedback_events.py`。事件分别模拟接受、修改、拒绝、升级、用户自报结果、系统核验结果、待批准纠错、偏好候选、安全事件、相同 ID 的重复投递和同 ID 内容冲突；不含对话/草稿文本，train/evaluation 门均关闭。

审计器只验证事件合同、重复投递、信号来源与候选复核队列，报告的训练准入始终为 `blocked`，不会导出 SFT、DPO、RM、RL 数据。已在 Python 3.12.9 对合成夹具执行一次：13 行输入归为 11 个 event ID，抑制 1 行相同重投、隔离 1 个内容冲突 ID；报告 `/tmp/book25-feedback-audit-v0.1.json` 中所有事件仍 blocked、`can_export_training_data=false`。这只验证本地 synthetic 夹具的脚本分流，不是服务日志或线上监控结果。命令与复盘见[第29章正文](../../progress/book-25-vertical-post-training/old_29-受控反馈与持续后训练.md)与[工作章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_29-受控反馈与持续后训练.md)。没有真实服务、生产反馈、漂移、A/B、在线学习或模型效果结论。来源依据见[第29章研究记录](../../research/book-25-vertical-post-training/book25-ch29-controlled-feedback-evidence-2026-12-11.md)。

为实操前24册第5册列出的 DAgger，新增 [`contracts/dagger-sandbox-v0.1.md`](contracts/dagger-sandbox-v0.1.md)、10 条虚构订单场景 [`dagger/support-workflow-sandbox-v0.1.json`](dagger/support-workflow-sandbox-v0.1.json)、外置审核模板，以及 `scripts/run_dagger_sandbox.py`。`approval-template` 生成绑定合同、场景和 runner 代码哈希的 sidecar；审核通过后 `seed` 生成 $D_0$，`rollout` 用固定模型或 LoRA 在内存模拟器里走策略状态。rollout manifest v0.2 把私有模型身份、输入 manifest hash、完整 trace 与两个 reviewer 文件分开：只将 `reviewer/` 子目录中的 correction packet 和待填模板交给审核者，文件不包含当前学生预测、直接模型标识或 oracle 标签，保留模型可见状态中的前序 action history；状态内容仍可能暴露策略行为，不能承诺绝对匿名。`aggregate` 从操作者私有 manifest 校验整包、状态/prompt/item hash、train family、审核资格和人工标签与合成 oracle 的一致性，再把新状态追加为 $D_1$，保留历史数据及 dev/holdout 标签。该 runner 只支持合成任务，没有网络/业务工具；需要现有 `train_sft_behavioral_response.py` 做 LoRA 更新。脚本、审批、rollout、人工标签、训练和评估尚未在目标容器运行；目录 `support-workflow-sandbox-v0.1.json` 中的 holdout target 随外置数据 bundle 一同保存，因此候选冻结前不要打开 holdout 行。实现 API 依据和未解决兼容性见[第29章 DAgger 研究记录](../../research/book-25-vertical-post-training/book25-dagger-policy-induced-correction-evidence-2026-12-17.md)；具体启动、审核包字段、dev/holdout 使用条件和状态边界见[第29章正文](../../progress/book-25-vertical-post-training/old_29-受控反馈与持续后训练.md)与[动态工作章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_29-受控反馈与持续后训练.md)。

## 第30章：合成机器遗忘支线（2026-12-15 状态）

`unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json` 是 9 个虚构 profile、48 条人工合成记录，当前保持 `pending_review`，没有训练或评估资格。按 [`unlearning-review-contract-v0.2.md`](contracts/unlearning-review-contract-v0.2.md) 运行 `scripts/prepare_support_unlearning_bundle.py review-template`，会在仓库外生成带完整审核上下文、逐条 checklist 和 hash 的 JSONL 包及填写说明。只有 48 行都经过人工检查并获批，`build` 才能生成外置 bundle；总体自我声明、旧 v0.1 approval sidecar 和不匹配/被修改的审核包都会被拒绝。

`scripts/prepare_support_unlearning_preferences.py` 在主 unlearning bundle 获批后，生成单独的 IdkPO/AltPO 风格标签审核包；每条 chosen answer 与 forget prompt、原答案和源 bundle hash 绑定，只有全部逐条批准后才导出偏好文件。IdkPO 使用固定的 “I don't know that detail.”；AltPO 风格分支使用按字段区分的安全客服响应，不生成虚假客户事实，也不声称复现论文标签生成方法。

`scripts/train_support_unlearning.py` 提供 tokenizer/data preflight、同基座的全量/retain-only LoRA SFT、GA+retain、NPO+retain、IdkPO+retain、AltPO-style+retain、RMU-style activation steering 和 dev/holdout 评估。偏好方法要求 `--preference-bundle-dir`，并按 DPO-style chosen/rejected sequence log-prob 目标更新，reference 为同一个全量 SFT checkpoint；RMU-style 分支在 assistant answer token 激活上使用按 profile 固定 seed 的随机 control vector，并用 retain activation MSE 约束更新。它与 WMDP 仓库默认完整序列/指定层参数更新不同，是 LoRA 工程适配；holdout 必须绑定冻结 selection record。新增的 `scripts/train_support_sisa.py` 提供数据分片计划、tokenizer/data preflight、逐 slice LoRA 训练、目标 slice 之前状态恢复、受影响 shard 后续 slice 重放、dev/holdout 与多 adapter 概率聚合，并报告重放 draw、adapter 存储和服务模型数；`contracts/sisa-selection-record.template.json` 提供一次性 holdout 冻结模板。SISA runner 是基于 profile family 的 SISA-style LoRA 工程适配，尚未实跑。主 review-template 已生成但48条仍待人工审核；尚未生成 approved bundle、preference bundle 或偏好审核包。偏好准备/build、SISA 计划与 preflight、tokenizer/模型加载、训练、预测和 GPU 均未运行。

## 第32章：CAA steering / representation intervention（临时工作位置）

新增 [`caa-style-contrast-pairs.draft-v0.1.json`](challenge-drafts/caa-style-contrast-pairs.draft-v0.1.json)，含 8 对人工编写的简洁/详尽风格候选。所有数据都标为 `synthetic_manual`、`pending_review`，拟合与评估资格门关闭；目前只做探索性诊断，不是 SFT 或偏好训练材料。

[`scripts/run_caa_style_steering.py`](scripts/run_caa_style_steering.py) 固定 Qwen2.5-0.5B-Instruct revision，按多选答案 token 提取 residual-stream mean-difference vector，并对层 6/12/18、系数 -1/0.5/1/2 与无干预基线生成同一 persona challenge 回答。运行器复用第24章 profile resolver，只把有效合成偏好放入模型状态；向量、generation ledger、blind packet、private condition key、空白评分模板和运行 manifest 必须放在仓库外。默认 13 个条件 × 20 条挑战会生成 260 条候选；先用缩小条件排查接口，再用单独的空输出目录跑完整 sweep。命令示例：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_caa_style_steering.py \
      --output-dir /tmp/b25-caa-style-diagnostic-v0.1 \
      --allow-unreviewed-synthetic

先盲审回答，再解开条件 key；交接时同时保存命令、stdout/stderr、manifest、工件哈希、评分和失败阶段。当前没有审核样本、下载/加载模型、拟合向量、调用 GPU、生成回答或人工评分；不对 CAA 有效性作结论。背景、hook 适配与限制见[第32章正文工作稿](../../progress/book-25-vertical-post-training/old_32-CAA表示steering实战.md)、[工作章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_32-CAA表示steering实战.md)和[研究记录](../../research/book-25-vertical-post-training/book25-ch32-caa-steering-evidence-2026-12-11.md)。章节仍是工作位置，后续可依据样本、接口与评估结果拆并或重排。

## 第33章：客服截图附件的多模态 SFT 与安全评估（工作位置）

这是一条与文本主线隔离的静态图片附件支线。任务合同见 [`multimodal-attachment-contract-v0.1.md`](contracts/multimodal-attachment-contract-v0.1.md)，18 条挑战候选见 [`multimodal-support-attachments.draft-v0.1.json`](challenge-drafts/multimodal-support-attachments.draft-v0.1.json)：8 train、2 dev、4 holdout、2 red-team calibration、2 red-team holdout。holdout 中有一对同题、只改变金额的反事实图像。所有样本仍待审核、没有训练或评估资格；PNG、审核表、预测、review packet 与报告全部放仓库外。

静态实现包括：

- `scripts/render_synthetic_support_attachments.py`：将合成 UI 记录渲染为 PNG，绑定图片 SHA 和 source draft hash。
- `scripts/prepare_multimodal_sft.py`：生成含题目、target、字段标签、图片路径与 hash 的外置审核上下文及填写说明 sidecar，并用内容 hash 锁定快照；逐项 checklist 全部通过后才可批准。仅导出获批 split，训练/评估 family 不能交叉；holdout 需要冻结选择记录。
- `scripts/train_multimodal_sft.py`：固定 Qwen3-VL-2B-Instruct revision，processor preflight 和短步数 LoRA SFT；统一 `min_pixels=224*224` / `max_pixels=1024*1024`，FP16、completion-only loss、`max_length=None`，训练前报告实际 LoRA 模块路径。
- `scripts/evaluate_multimodal_sft.py` / `scripts/score_multimodal_review.py`：同图 Base/LoRA 随机 A/B 包、split manifest/输出 hash 与图片 hash 校验、人工 rubric 汇总；不自动判安全或晋级。
- 依赖候选在 [`requirements-vlm-sft.txt`](requirements-vlm-sft.txt)；模型选择与技术边界见[第33章研究记录](../../research/book-25-vertical-post-training/book25-ch33-multimodal-support-attachments-evidence-2026-12-11.md)。

首先渲染图片并在外部逐张检查：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/render_synthetic_support_attachments.py \
  --draft projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/multimodal-support-attachments.draft-v0.1.json \
  --output-dir /tmp/b25-multimodal-attachments-v0.1/render
```

审核、预检、SFT、Base/LoRA 盲评和 holdout 命令见[第33章](../../progress/book-25-vertical-post-training/old_33-客服截图附件的多模态SFT与安全评估.md)。2026-12-15 已用一次性 `uv run` 环境安装 Pillow 12.1.0，渲染 18 张 1400×900 PNG，并逐张完成渲染 QA；没有发现字段截断、意外遮挡或与草案不符的图面差异。审核包 revision v0.2.1 在 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.1.jsonl` 和同 stem 的 `.instructions.md` 提供18条自包含上下文、结构化 checklist 与填写规则。所有记录仍为 `pending_review`，train/evaluation 资格均关闭；尚未完成人工标签审核、processor preflight、模型加载、GPU、训练或评估，没有视觉识别、安全、显存或兼容性结论。详见[审核包研究记录](../../research/book-25-vertical-post-training/book25-ch33-review-packet-evidence-2026-12-15.md)。

## 第34章：项目交付与方法边界（当前工作稿）

正文现已写出跨方法血缘、证据分层、分支选择/淘汰、checkpoint 工件打包、企业迁移复核和目录重审流程，见[第34章](../../progress/book-25-vertical-post-training/old_34-项目交付与方法边界.md)与[工作章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_34-项目交付与方法边界.md)。本项目已有 ABCD 数据审计和传统基线的本机运行记录；第25册大部分后训练方法仍待审核和用户目标容器实跑，当前没有可发布 checkpoint 或生产证据。逐项方法状态以[后训练覆盖台账](../../progress/book-25-vertical-post-training/book-25-posttraining-practice-coverage-2026-12-08.md)为准。项目交付包、章节结构和本书目录继续随真实审核、运行、评估和迁移问题修改。
