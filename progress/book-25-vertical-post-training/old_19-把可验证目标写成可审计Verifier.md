# 第十九章：把可验证目标写成可审计 Verifier

## 先问清楚：程序到底能替我们判什么

我们已经有 ABCD 的多轮客服数据，也有动作名称和相应的客服指引。乍看之下，很容易把指引里的动作当成“正确答案”，给模型输出写一个动作白名单，再把通过白名单当作奖励。但这一步会把三个不同的问题混为一谈：数据里记录了什么事件、固定版指引写了什么步骤、在一个真实业务状态下客服应该建议什么动作。

目前项目中的十条动作状态边仍待业务审核，不能据此实现“菜单建议正确性” verifier。为先把可验证奖励的工程链跑起来，我们选 ABCD 固定版本中的 `raw_action_event`：目标记录已经被数据转换器确定为 action event，模型只需复现源记录里的动作名。它是可自动核对的来源观察，却不等于业务上正确、符合政策或能解决客户问题。固定版数据和转换代码说明了源字段及历史截断方式；项目也把它单独定义为记录复现任务。[ABCD 固定版数据说明](../../projects-25-vertical-post-training/external/abcd/README.md)、[项目中的任务合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/task-behavior-contract-v0.3.md)

Verifier 的职责很窄：把一条完成结果和它有权使用的合同、参考记录进行比较，然后给出可追溯判定。它不是另一个模型，也不能替未审核的标签创造可信度。后续如果人工审批了某条合成政策轨或菜单合同，我们应为那条轨道另建 verifier 与 reward 版本，不把它塞进当前 `raw_action_event` 分数。

## 19.1 先把目标与证据来源绑在一起

这条任务线的模型输入只包含目标 action 事件之前的历史，target 是源数据中记录的动作名；生成 prompt 时不能把 target 或未来事件放进去。当前 `raw-action-event-sft-v0.4` 转换合同只纳入至少有一轮先前客户历史的 action 行；train/dev 预期行数为 29,186 和 3,684，测试集未导出。v0.3 的精确输入审计曾发现空历史 prompt 映射三个不同动作标签，因此新合同与现有线性基线保持相同的 customer-context eligibility。准备好的 train/dev 文件和 lineage sidecar 由 manifest 绑定；行数是固定导出流程的输入校验，不是模型效果指标。详细的数据审计和修订过程见[第九章](old_09-监督微调SFT.md)。

这条 verifier 评判的是“记录标签是否精确复现”。它不会判断：

- 给定 `gold_next_step=take_action` 的条件是否在部署时已知；
- 记录里的动作是否符合当前 intent 的菜单；
- 身份核验、动作顺序、金额、重试或结束条件是否满足；
- 客服或消费者是否因此得到更好的结果。

其中 `gold_next_step=take_action` 只用于构建离线任务样本，不属于模型当轮可见输入。ABCD 的动作事件和固定版指引各有用途，不能把一个轨道上的匹配率挪作另一个轨道的政策指标。[原始 action event 参考合同](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/raw-action-event-reference-contract.md)

当前更广义的政策挑战也有清楚的准入边界：合成来源、假设版本、逐例审批和 train/dev/heldout 资格必须分别保存；十条菜单状态边全部 pending，`approved_menu_recommendation` 尚未开放。因此本章先做来源目标上可机器判定的窄实验。它帮助我们把 verifier 接到后续 RLVR 流程，并不代表复杂业务标签已解决。

## 19.2 把完成结果拆成能定位问题的判定

对本任务，模型只输出一个 JSON object：

```json
{"action_name":"verify-identity"}
```

`action_name` 必须来自固定版本 ontology。Verifier 按下面的顺序判定：

1. **数据与规则准入：** 固定 ABCD commit、数据集哈希、ontology 哈希、split、data/lineage 哈希和行号对应关系都一致；任何整体不一致都停止审计。
2. **输出解析与格式：** 必须是一个完整 JSON object，不能带 Markdown 围栏、前后说明、额外字段、重复键或空动作值。
3. **动作集合：** 解析出的动作名必须存在于 pinned ontology。
4. **结果匹配：** 格式和集合都通过后，才将预测动作名与该 `sample_id` 的 source-event target 作精确比较。

这里保留三态结果：

| 状态 | 何时返回 | 对训练奖励的处理 |
| --- | --- | --- |
| `pass` | 数据血缘有效，输出格式有效，动作在 ontology 内，且精确匹配 source event | reward 为 1 |
| `fail` | 参考记录有效，但输出不满足格式/集合合同，或动作与记录不匹配 | reward 为 0，并记录原因码 |
| `unknown` | 参考 target、来源或逐行血缘不足，不能证明应采用哪个动作 | 审计报告保留 unknown；单任务训练准入拒绝该行 |

不要把“参考不可信”和“模型答错”都编码成 0。前者是我们不知道奖励该是什么，后者是答案违反了可验证合同。总体 manifest 或 hash 错误时则直接终止整次运行，避免把错版本下的所有预测统计成失败。

严格 JSON 也有边缘情况。Python 3.12 的标准 `json` 模块默认遇到重复键时会保留最后一个值；其 `object_pairs_hook` 可以在构造字典前观察键值对。本项目 verifier 利用这个钩子拒绝重复键，并拒绝额外字段与非标准数值常量。这样 `{"action_name":"send-link","action_name":"verify-identity"}` 不会因为解析器选了最后一个值而误获奖励。[Python 3.12 JSON 解码文档](https://docs.python.org/3.12/library/json.html)

项目实现位于 [`verify_raw_action_event.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py)。同一个 `verify_completion()` 同时服务离线审计和 GRPO callback，保证“评估时怎样判”和“训练时怎样给奖励”共用一条规则。callback 拒绝缺失/异常的 gold target；数据问题应该在构建训练集时修，不该在 reward 里悄悄跳过。

## 19.3 结果奖励不要被格式分冲淡

这条轨道的主奖励是严格的二元结果：通过完整合同且复现源标签，记 1；其他可判定输出记 0。格式合法率独立记录为诊断指标，但不作为一项可以单独赚分的正奖励。否则模型可能学会“总是输出格式正确的 JSON”，即使动作全错也拿到部分 reward；这种优化方向提高的是包装，不是 source-event accuracy。

训练报告与 verifier 报告应至少分开看：

- `format_valid_rate`：completion 是否是含唯一 `action_name` 字符串字段的 JSON object；
- `action_in_ontology_rate`：解析出的动作是否属于 pinned ontology；
- `output_contract_valid_rate`：JSON schema 与动作集合两道门都通过的比例；
- `exact_event_accuracy`：记录动作名是否匹配 source event；
- `macro_f1` 和 per-label F1：错误是否集中在少数动作类别；
- reason code 计数：格式无效、额外字段、重复键、ontology 外动作、动作不匹配各有多少。

对 GRPO，二元 reward 还有一个直接的工程后果：同一 prompt 采样的 completion 可能全为 0，也可能全为 1。这样的组没有可区分的奖励信号。项目 callback 因而还记录组内 reward 方差和全平组比例；如果 rollout 几乎全平，先检查任务难度、格式失败、生成长度和 verifier 输入血缘，不能仅靠叠加一个格式分把训练曲线“做活”。下一章再结合 GRPO 的组内优势具体判断是否继续训练。

TRL v1.19.0 的 `GRPOTrainer` 允许传入自定义 reward callable；它可以读取 `prompts`、`completions` 以及数据集中 prompt 之外的其他列，例如隐藏的 `gold_action_name`，并返回每条 completion 的 reward。文档也允许返回 `None` 表示该 reward 对某条样本不适用；但当前这是单任务数据集，缺 gold 属于数据错误，所以本项目 callback 选择拒绝，不把错误数据当成“不适用”。多个 reward function 会相加或按配置加权，这更说明必须先把 hard gate 定清楚，不能只看一个总分。[TRL v1.19.0 GRPO 自定义奖励文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer#using-a-custom-reward-function)

## 19.4 用独立预测审 verifier 的输入与判定

命令行审计器读取第六章准备的数据目录、固定 ontology 和模型生成的 JSONL。预测文件每行只允许 `sample_id` 与 `completion`，reference 从已校验的数据文件和 lineage sidecar 读取。预测文件不能夹带自行填写的 gold 标签，也不能存进仓库。

raw-action SFT runner 在 dev 解码时会同时生成 `verifier-predictions.jsonl`，它只含 `sample_id` 和原始 completion；第二十章 GRPO runner 也按相同格式输出 greedy dev predictions。模型生成完成后，可以先用稳定 dev 子集快速审计；子集模式必须显式传 `--allow-subset`，报告会保留覆盖率。切换到全 dev 时，去掉该参数并要求每个 dev `sample_id` 都有唯一预测：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-sft-assistant-only/verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev \
  --allow-subset \
  --report /tmp/book25-sft-assistant-only/dev-verifier-report.json
```

一个预测文件行形状如下。这里的 ID 和 completion 仅示范接口，并非项目实测输出：

```json
{"sample_id":"<source-sample-id>","completion":"{\"action_name\":\"verify-identity\"}"}
```

如果 `completion` 是 conversational list，也可保存为一个 assistant message。报告不会保存模型输入对话，只记录 sample ID、解析出的动作名、失败原因和指标。任何重复/未知 `sample_id`、不完整的全量覆盖、manifest hash 不一致或 ontology 版本错误都会使审计失败关闭。

代码中的验证路径目前只做了静态审阅，尚未在用户目标容器运行。因此以上命令是交付后的操作入口，不是已经产生的结果。第一次运行请先检查固定数据路径、ontology hash、完整 dev 覆盖和 prediction 序列化；再根据报告中的 parser/ontology 失败回放原始 completion。当前没有通过率、macro-F1 或 GRPO 收益数字可报告。

## 19.5 冻结可复现的 reward 与 verifier 版本

一次可复核的 verifier 结果需要能还原“当时依据什么给了这个分数”。本工具的报告绑定：

- ABCD source commit 和源数据 SHA-256；
- ontology、数据 manifest、data、lineage 与 predictions 文件 SHA-256；
- `target_mode`、split、预测覆盖率和完成格式；
- completion contract 与 verifier 版本、verifier 脚本 SHA-256；
- format validity、exact event accuracy、macro-F1、失败 reason code；
- 解释边界：这是固定数据里的 source-event 复现。

在当前工程条件下，这些 hash 能帮我们发现换了数据或文件版本，不等于密码学签名，也不能证明上游标签是业务真理。Verifier 代码、动作 ontology、输出合同或 target 口径发生变化，都创建新的版本号和报告；旧 checkpoint 若还要比较，必须用新版本重新打分。训练、开发和留出数据保持各自用途，不拿选择过程中重复查看的 split 包装成新的 holdout。

这条 verifier 做成后，流程中“生成→判定→分组 reward→训练更新→独立评估”有了可执行接口。但它仍只回答源记录复现问题。若后续项目要让模型判断身份、政策、动作顺序或全球用户安全，需要先补足版本化合同、歧义样本、人工审核和不确定性标签，再按新目标扩展目录与 verifier；不能因为程序已经输出了 0/1，就把未决政策变成自动奖励。
