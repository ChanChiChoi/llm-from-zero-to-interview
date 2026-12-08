# 多轮客服流程建议项目

这是第二十五册的个人学习笔记与工程复现项目，不以出版、商用或牟利为目标。项目用公开对话数据研究怎样让模型为人工客服提出下一步流程建议；不接真实订单/支付系统，不执行退款或改址等动作，不自动向客户发送回复。

## 项目目标

输入截至当前轮的客服对话和允许客服使用的流程指引，输出受约束的意图/子流程、下一步类型、动作和值建议，由人工客服确认。主任务将在完整数据字段审计和首轮基线之后确定，不先把所有标注任务一股脑纳入训练。

ABCD 数据集适合作为复杂的启动样本，因为同一数据集包含多轮人际对话、客服流程指导和逐轮动作类标注，可以沿一条项目线观察上下文缺失、流程前置条件、值填充、长对话和错误级联等问题。它是特定在线零售场景下的数据，不等于任何企业的生产客服日志。

## 数据源与首轮审计

- 官方仓库：<https://github.com/asappresearch/abcd>
- 固定版本 README：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md>
- 固定版本 ontology：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/ontology.json>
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

数据结构审计脚本位于 `scripts/audit_dataset.py`，可以用 `python3 projects/customer-support-workflow/scripts/audit_dataset.py --data /path/to/abcd_v1.1.json.gz --ontology /path/to/ontology.json --output projects/customer-support-workflow/reports/dataset-audit.json` 重跑。审计报告不保存对话文本、场景值、target 值或文本哈希，摘要保存在 [`dataset-audit.json`](reports/dataset-audit.json)。

本地逐轮 target 审计显示，锁定 JSON 的 train/dev/test 中，`targets[1]` 的非空值只观察到 `retrieve_utterance` 与 `take_action`，null 数量与 customer 轮数一致：

| split | `retrieve_utterance` | `take_action` | null（customer 轮） |
| --- | ---: | ---: | ---: |
| train | 75,985 | 29,190 | 71,259 |
| dev | 9,600 | 3,684 | 9,096 |
| test | 9,544 | 3,608 | 9,017 |

固定版本的[官方 README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)和[ontology](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/ontology.json)将 next-step 列为三种；固定版本的[官方 `utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)解释了两种口径的差别：CDS 预处理在读完每段对话后额外构造一个终止样本，将最后一轮 targets 复制后把 `targets[1]` 改成 `end_conversation`，并将回复排序目标 `targets[4]` 设为 `-1`。因此，原始 JSON 的逐轮统计看不到该类，但官方转换后的 CDS 样本包含它；按当前 10,042 段对话，该转换会新增 10,042 个终止样本。审计报告只统计原始文件，后续若复现 CDS，应另报转换后样本数并核对样本上下文与标签来源。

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
uv sync --project projects/customer-support-workflow --frozen
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/build_decision_samples.py \
  --data /path/to/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/baseline_next_step.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects/customer-support-workflow/reports/next-step-text-baseline.json \
  --errors-output /tmp/book25-decision-samples/dev-predictions.jsonl
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/baseline_speaker_transitions.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects/customer-support-workflow/reports/speaker-transition-baseline.json
python3 projects/customer-support-workflow/scripts/sample_dev_errors.py \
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
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/audit_policy_catalog.py \
  --data /path/to/abcd_v1.1.json.gz \
  --ontology /path/to/ontology.json \
  --guidelines /path/to/guidelines.json \
  --kb /path/to/kb.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects/customer-support-workflow/reports/policy-catalog-audit.json

uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/build_decision_samples.py \
  --data /path/to/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples

uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/baseline_subflow_guideline.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects/customer-support-workflow/reports/subflow-guideline-baseline.json \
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
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/baseline_action_event.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --ontology /path/to/ontology.json \
  --report projects/customer-support-workflow/reports/action-event-baseline.json \
  --errors-output /tmp/book25-decision-samples/action-event-predictions.jsonl
```

本轮不使用 test；但项目更早的结构与固定启发式诊断曾读取 test，故不能称其为完全盲测。83.33% 只表示在 gold action 行中复现记录标签的比例。它不评价菜单合法率、顺序/前置条件、动作值、next-step 与动作串联或整段任务成功；不能作为客服建议质量或 SFT 立项依据。

### 集合外动作复核：先分清事件预测与建议选择

第二轮仍用 gold intent 隔离四个显式无序 flow。将 `guidelines.json` 的按钮名映射为 action label 后，四个指引动作集合都与各自 KB 成员完全一致。此前 74 个未解决样本按互斥优先级拆为：34 个 gold action 不在当前子流程菜单/KB，35 行历史含集合外动作，3 个 gold action 已出现，2 行历史有重复 action。独立标志会重叠：49 行历史曾包含集合外动作，其中集合外历史标签在后续决策前缀中累计出现 73 次；同一 raw action turn 可能重复计入。四类标志的并集仍为 74 行。

34 个集合外目标涉及 10 个标签，全部存在于全局 ontology，且在其他 intent 的 KB 中出现。固定 ontology 把动作分为 `kb_query`、`interaction`、`faq_policy`。例如 `pull-up-account` 是常见的其他流程动作，`search-faq`/`search-pricing` 是 FAQ/检索类事件，`record-reason` 是带值的交互事件。原始 event 流因此不能直接等同于客服面前的当前子流程动作菜单。更进一步的 283 行统计、动作类型、交叉出现次数和匿名 ID 见[集合例外审计](reports/action-set-exception-audit.json)与[复核记录](reports/kb-action-order-review.md)。

在训练或选择规则之前要决定预测对象：复现下一条 raw action event，或从当前已核验的指引菜单推荐一个客服操作。前者保留全局事件类别和事件历史；后者要把菜单外准备/检索事件作为单独事件层或显式未决标签处理。重复 action 也需按动作核对重试语义和副作用，不可统一去重或默认可重复。两条路线都不等于策略合规率。

复现 strict-prefix 参照：

```bash
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/baseline_kb_action_sequence.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --next-step-predictions /tmp/book25-decision-samples/dev-predictions.jsonl \
  --intent-predictions /tmp/book25-decision-samples/subflow-dev-predictions.jsonl \
  --kb /path/to/kb.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --report projects/customer-support-workflow/reports/kb-action-sequence-baseline.json \
  --errors-output /tmp/book25-decision-samples/kb-action-dev-review.jsonl
```

复现无序流程的局部集合诊断：

```bash
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/audit_action_order_modes.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines /path/to/guidelines.json \
  --kb /path/to/kb.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects/customer-support-workflow/configs/action-order-modes.json \
  --report projects/customer-support-workflow/reports/action-order-mode-audit.json
```

该诊断使用 gold 子流程作为 oracle，只检查动作是否仍在剩余集合中；它不选择或排序下一动作，也不构成端到端结果。

复现集合例外与动作范围复核：

```bash
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/audit_action_set_exceptions.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines /path/to/guidelines.json \
  --kb /path/to/kb.json \
  --ontology /path/to/ontology.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects/customer-support-workflow/configs/action-order-modes.json \
  --report projects/customer-support-workflow/reports/action-set-exception-audit.json
```

复现全部 55 个 intent 的动作菜单、顺序语言和 dev 事件范围审计：

```bash
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/audit_intent_action_contracts.py \
  --dev-samples /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --guidelines /path/to/guidelines.json \
  --kb /path/to/kb.json \
  --ontology /path/to/ontology.json \
  --mapping projects/customer-support-workflow/configs/intent-guideline-map.json \
  --modes projects/customer-support-workflow/configs/action-order-modes.json \
  --report projects/customer-support-workflow/reports/intent-action-contract-audit.json \
  --review-matrix projects/customer-support-workflow/reports/action-state-review-matrix.json
```

该脚本仅读 dev 的 customer-context gold `take_action` 行；gold intent 只用于隔离每个动作集合的 oracle 诊断。序列 marker 仅作来源文本线索统计，不自动判定固定顺序或条件流程；test 不读取，报告不存对话正文。

复现 dev 值映射、终止与重复事件诊断：

```bash
uv run --project projects/customer-support-workflow --frozen python projects/customer-support-workflow/scripts/audit_action_values_and_states.py \
  --data /path/to/abcd_v1.1.json.gz \
  --dataset-audit projects/customer-support-workflow/reports/dataset-audit.json \
  --ontology /path/to/ontology.json \
  --output projects/customer-support-workflow/reports/action-value-terminal-repeat-audit.json
```

该脚本只对 dev 行计数，不输出原始值或文本；它的 ontology/原始标记统计是候选路径 triage。终止样本数按固定 CDS 源码推导，重复事件不解释为可重试或幂等。

精确复放固定 CDS value mapper（需要已缓存的 `transformers` / `tokenizers` 包和固定 BERT 词表）：

```bash
curl --fail --location --silent --show-error --output /tmp/book25-bert-vocab-86b5.txt \
  https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt
uv run --no-project --python 3.12 --with transformers==4.48.3 --with tokenizers==0.21.4 \
  python projects/customer-support-workflow/scripts/audit_action_values_with_tokenizer.py \
  --data /path/to/abcd_v1.1.json.gz \
  --dataset-audit projects/customer-support-workflow/reports/dataset-audit.json \
  --ontology /path/to/ontology.json \
  --vocab /tmp/book25-bert-vocab-86b5.txt \
  --output projects/customer-support-workflow/reports/action-value-tokenizer-audit.json
```

## 使用条件与数据处理边界

项目按个人学习笔记和工程复现推进，不计划出版、商用或牟利。官方仓库包含 MIT LICENSE，但 README 未明确该声明对每个数据资产的覆盖范围；在项目记录中保留该许可来源和数据使用限制，不把这项核验当作当前选题的阻断。原始数据放在本地或临时目录，不提交到版本库，也不随书稿复制发布。

数据集论文描述的是人参与的在线零售客服场景；仓库将 scenario 中的个人、订单和产品信息描述为虚构信息。不能把真人参与的对话写成企业生产日志，也不能把虚构身份字段表述为真实企业数据脱敏验证。

## 项目阶段与决策门

### 两种数据扩展路线

- **问题先行**：针对意图歧义、长上下文、缺字段、用户改口、流程冲突和范围外请求等攻关点，先设计并审核挑战样本，再用实验比较合适的处理方法。
- **知识先行**：先加入有版本的垂域知识或角色/个人人设信息，例如会员/用户画像、商品或服务条款、领域术语和偏好，再设计符合客服场景的样本检查模型是否会正确使用。

每条新增样本都标记原始/人工构造/合成来源、设计目的、父样本或知识版本、生成方式、标签依据和审核状态。原始 split、训练增强集和独立挑战评估集分开报告；用于训练的扩展样本不能同时充当挑战测试。test 已用于固定启发式诊断，不参与后续迭代选型。新增样本是人为构造的工程练习，不能被描述为真实客户流量分布。

已根据用户名找回与订阅续费两组 train/dev 近邻候选建立四条 v0.1 初始[合成挑战样本草案](challenge-drafts/README.md)，并新增五条 v0.2 身份核验时间/账户边界样本；共九条，仍全为待审且不可训练、不可评估。候选 ID 仅是设计灵感，不是确认的父样本关系；草案没有复制原对话，也没有金标。原样本 002 缺少核验事件 ID、时间戳和账户绑定，只能测试元数据不足；新增样本才覆盖 899/900/901 秒、账户不匹配和时间戳缺失。15 分钟是本项目的合成实验变量，不是 ABCD 规则或行业标准。详情见[审核登记表](challenge-drafts/review-register.md)、[政策轨道评估草案](challenge-drafts/policy-track-assessment.md)与[决策记录契约](challenge-drafts/decision-record-contract.md)。

本轮将参考记录按目标拆成 raw action event、固定脚本和合成政策轨三类：[`raw action event 契约`](challenge-drafts/raw-action-event-reference-contract.md)只接受固定源里的 action 目标轮；[`字段来源与 lineage 审计`](challenge-drafts/challenge-field-lineage-audit.md)回查发现，四个近邻候选 ID 全是 agent 回复行（`retrieve_utterance`，action 标签为空），不能用作 raw action reference。候选文件现有 17 条记录：002、005–009 的两条身份轨共 12 条，001 的固定身份因子约束、003 的两种金额处理、004 的固定 `$99` 脚本及合成账单冲突处理共 5 条。它们仍待审、所有资格门关闭；固定脚本的输出不外推为生产政策。审计还区分了 002 整组结构化核验字段缺失与 009 显式 `verified_at: null`；001/004 的 `synthetic` 来源标记只补 provenance 元数据，本轮新增候选 reference 未改动原挑战文本或把候选升级为金标。

### 企业式复杂度模拟维度

ABCD 这个公开基准提供固定 schema、数据切分和预设标注；企业系统还可能遇到字段漂移、历史记录不齐、标签口径分歧、规则版本并存和反馈链条不完整等问题。后续可在不改写原始 split 的前提下，为项目加入受控模拟层：同一业务字段的多种写法或缺失、标签边界重叠/标注分歧、流程/政策版本更新、长尾动作序列、跨多轮才出现的条件、用户改口、上下文截断、人工修正与流程外请求。每种变化都单独开版本并设定想回答的问题；先看它是否引入目标失败，再比较处理方案。模拟层用于建立攻关案例，不声称复现了某家企业的数据分布。

1. **数据门**：固定来源与哈希，理解字段、标签和切分；发现泄漏、缺失或不可用字段时先收缩任务。
2. **首轮基线门**：比较规则/状态机、检索和适合主任务的轻量模型，按实际错误决定后续路线。
3. **训练门**：只有证据显示模型适配可能解决未达标问题时，才运行 SFT/LoRA。
4. **难例门**：从验证错误与人工审阅中建立独立挑战集，再公平比较补标、指引修订、检索、合成样本和训练方案。后续不以 test 反复选型；由于 test 已有固定启发式诊断，若需要完全盲的最终评估，应另建带来源与审核记录的挑战留出集。
5. **服务门**：输出经过 schema 与流程规则校验，交人工确认；不触发真实业务副作用。

每个门之后都重看后续大纲和目录。详细修改触发条件、决定和章节影响写入仓库 progress/，外部数据集事实与来源写入 research/。

### Train/dev 近邻筛查：区分整段重复和共享话术

为补完整精确字符串检查，新增 [`audit_conversation_template_overlap.py`](scripts/audit_conversation_template_overlap.py)。它从 train/dev 导出的决策样本中每段对话取最长的已观察决策前缀（train 8,034 段、dev 1,004 段），不把它冒称为完整对话。规范化精确匹配为 0/1,004。词语 1–2 gram 与字符 3–5 gram TF-IDF 均只在 train 拟合，再为每个 dev 前缀取一个 train 最近邻；向量配置、文件 hash 和完整相似度分布见[机器报告](reports/conversation-template-overlap.json)。

以 `0.70` 作为候选队列门槛时，两种近邻视图合计有 18 条记录，覆盖 11 个 dev 对话；合并重复视图后共有 12 个 train/dev 候选对。字符相似度最高为 0.8353，词语最高为 0.7945。逐候选对复核后，10 对主要是 FAQ/知识答复、检索或排障话术复用；另有用户名找回与订阅续费两对像同一任务脚本家族的变体，但没有父案例字段可确认来源关系。其中一条 dev 前缀在两个视图中命中不同 train 对话，第二个近邻也共享了同主题收费 FAQ 的近似答复。12 对都不是已确认的完整对话重复。候选 ID、重合轮次与逐例判断见[近邻候选复核记录](reports/conversation-template-overlap-review.md)。

固定 ABCD source 的 scenario 对象及 personal/order/product 子对象也做了 canonical JSON 精确哈希比较：完整 scenario 在 train/dev 间匹配 `0/1,004` 个 dev 记录；personal 匹配 `54/1,004`，order `0/1,004`，product `886/1,004`。常见 product 重合不是父案例证据，两个任务脚本家族候选的完整 scenario 与 personal 对象也不同。ABCD 未提供稳定父案例 ID，因此不同 scenario 是否来自同一生成模板仍无法确认。汇总见[来源场景审计](reports/scenario-overlap-audit.json)。

`0.70` 尚未用人工标注校准；TF-IDF 只筛词面近邻，不能识别语义改写。当前没有据此删除样本或重切官方 split。ABCD 上的共享身份、模板或话术是否影响指标没有测量。前缀近邻使用 train/dev 样本文件；scenario 脚本从一个 JSON 对象解析源数据，会把含 test 键的对象载入内存，但统计只访问 train/dev，没有比较或评分 test。项目此前也对 test 做过固定结构诊断，所以它仍不能称为完全盲测。方法的外部支持范围和适用边界见[研究证据记录](../../research/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)。

复现命令：

```bash
uv run --project projects/customer-support-workflow --frozen \
  python projects/customer-support-workflow/scripts/audit_conversation_template_overlap.py \
  --train /tmp/book25-decision-samples/train.jsonl.gz \
  --dev /tmp/book25-decision-samples/dev.jsonl.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects/customer-support-workflow/reports/conversation-template-overlap.json \
  --candidate-output /tmp/book25-decision-samples/template-overlap-review.jsonl
```

按来源 `scenario` 与子对象精确核对 train/dev，命令会校验 source hash；源文件路径按本地保存位置调整：

```bash
uv run --project projects/customer-support-workflow --frozen \
  python projects/customer-support-workflow/scripts/audit_scenario_overlap.py \
  --data /tmp/book25-abcd-v1.1.json.gz \
  --manifest /tmp/book25-decision-samples/manifest.json \
  --report projects/customer-support-workflow/reports/scenario-overlap-audit.json
```
