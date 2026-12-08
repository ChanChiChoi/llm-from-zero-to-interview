# 第 25 册：下一步预测的策略上下文与目标选择证据

**检索日期：** 2026-12-04  
**问题：** 当前 raw `retrieve_utterance` / `take_action` 二分类是否足以代表客服流程建议；策略指引与目标定义对工程评估有什么影响？  
**范围：** ABCD 原论文、固定仓库版本及客服推荐工程实践；用于解释本地首轮错误，不为本地结果提供替代证据。

## 外部来源

1. **Chen et al. (2021), ACL Anthology：**[Action-Based Conversations Dataset: A Corpus for Building More In-Depth Task-Oriented Dialogue Systems](https://aclanthology.org/2021.naacl-main.239/)，NAACL 2021，论文正文第 1、3、4、6 节。
   - 论文把 ABCD 的难点描述为：用户请求与公司 policy/guidelines 必须共同约束多步动作，动作有先后顺序，既往动作会改变后续状态；对话代理的下一步是回复、执行动作或结束会话三选一。
   - 论文报告其模型在对话历史之外使用 Agent Guidelines 后表现更好，移除动作上下文后表现下降。该结果是论文自己的固定任务和模型设置，不能当成本地实验结果或企业效果保证。
   - 论文摘要将 55 个 intent 与受策略约束的独特动作序列联系起来。这支持把动作序列作为项目的可复现起点；但不证明仓库 KB 列表是包含条件分支、已执行动作和回退规则的完整在线状态机。

2. **ASAPP 固定仓库 revision：**[README at `6b8700c`](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)、[`guidelines.json`](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)、[`kb.json`](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/kb.json)。
   - 固定版 README 将 `scenario.flow/subflow` 描述为生成 prompt 时使用的 ground-truth intent，并把 guidelines 与动作映射资料作为独立数据文件说明。
   - 本地从上述固定 revision 获取的 `guidelines.json` 结构按 flow、subflow 组织动作指引；`kb.json` 则为 subflow 提供动作序列。它们可以用于实现显式政策输入/规则对照，但不能把 `scenario.flow/subflow` 当作端到端在线输入。

3. **ASAPP 工程博客：**Chris Fox，[Learning to recommend what agents should do](https://www.asapp.com/blog/learning-to-recommend-what-agents-should-do)，2021-11-11。
   - 作者描述了一个客服推荐功能的目标设计：直接预测员工是否使用某功能，可能学到生产人员受激励影响后的实际行为，而非建议何时有用；另一个目标虽然有高 accuracy，却把建议过多放在普通会话收尾，而不是功能真正需要的场景。后续目标组合了闲置时长、下一事件类别和辅助消息识别。
   - 这是作者报告的单个 ASAPP 功能案例，可支持“训练目标和评估分母要贴近建议用途”的实践提醒；不能推广为所有客服推荐系统都需相同标签，也没有公开可复用于本地项目的阈值。

4. **scikit-learn 官方指标文档：**[`confusion_matrix` 1.9.1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)。矩阵的第 `i` 行、第 `j` 列表示真实类 `i` 被预测为类 `j` 的样本数；用于正文明确错分方向。

5. **固定版 ABCD 仓库中的动作顺序语义：**[README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)、[guidelines.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)、[kb.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/kb.json)，revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`。
   - README 与论文摘要将 55 个 intent 描述为需要动作序列的任务；同一固定版 `guidelines.json` 对 `credit_card`、`shopping_cart`、`search_results`、`slow_speed` 的 instructions 明确写出动作可任意排序/需打乱顺序。配套 KB 仍给这些 intent 保存动作数组。
   - 这两类资源共同说明：数组结构本身不足以证明其排列就是所有任务的强制执行顺序。可以确认四个任务指引给了无序措辞；但材料没有解释 KB 数组与该措辞的规范关系，也不说明其他 51 个 intent 一定按固定顺序执行。
   - 证据仅描述锁定公开数据版本的任务指引和文件结构，不是任何企业的生产流程或策略审批。

6. **固定版动作本体与任务动作菜单：**[ontology.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/ontology.json)、[guidelines.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)、[kb.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/kb.json)，同一固定 revision。
   - `ontology.json` 将动作标注分在 `kb_query`、`interaction`、`faq_policy` 三组，并分别列出动作及可能的值字段；因此 `targets[2]` 的动作名本身并不等于一个同质的、直接面向客户的建议类别。
   - 对四个明确无序的故障处理子流程，逐个把指引 `actions[].button` 对齐到动作标签后，四组指引动作与对应 KB 动作成员完全相同；指引和 KB 给的是当前子流程菜单/集合，不能据此推定所有原始 action 事件都只会取自这个集合。
   - 本体定义了全局动作和值槽位，但没有定义某动作在某对话阶段是否属于客服建议、准备性操作、检索/系统事件，也没有定义动作可否重复、是否幂等或何时可以重试。这些语义不能仅由动作类型或全局枚举推出。

7. **指引叶节点中的动作说明和局部顺序：**固定版 [guidelines.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)，重点核对 `actions[].type/button/text/subtext` 与叶节点 `instructions`。
   - 具体动作对象除按钮名外还包含操作说明、输入值和条件文本。四个 troubleshooting 指令允许不同动作任意排序，但 `Make Purchase` 自身仍按收集卡号、有效期、商品短语并点击按钮的局部步骤执行（例如固定文件 1604、1618、1633、1648 行附近）。因此，“一个工具动作内部的字段/交互顺序”不能推出“不同动作按钮必须按同一全局线性序列调用”。
   - 论文对 ABCD 的总体任务描述强调 subflow 对应独特动作序列及正确顺序；固定叶节点指引则提供具体任务措辞。实作时应同时保留全局任务描述与更具体的叶节点说明，并把顺序证据限定到它实际描述的层级。
   - 叶节点动作列表不一定完整呈现所有条件操作：例如 `manage_pay_bill` 的字段说明会引用 KB 查询 `Subscription Status`；`manage_extension` 的条件升级路径会提到 `Notify Internal Team`，虽然该按钮不在这一叶节点的直接 actions 列表。文字中出现另一个按钮可以是条件/跨流程操作，不应自动并入当前无条件候选菜单。
   - 以上是固定公开任务材料的结构事实，不裁定某个引用操作在线是否可推荐，也不解决 `type` 与 ontology action family 不一致时哪一份字段应优先。

8. **固定版值标签映射、忽略规则与评估分母：**[值映射处理器 `utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)、[训练入口 `main.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/main.py)、[评估器 `utils/evaluate.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/evaluate.py)，同一固定 revision。
   - `value_to_id` 对 ontology enumerable category 做值查表；对非枚举字段，则在过滤后的历史 token 中查找 `<field>` 标记。默认标签为 `-1`；AST processor 对映射失败的 value 样本不追加，CDS 仍保留决策行但 value label 可能为 `-1`。
   - 训练使用 `CrossEntropyLoss(ignore_index=-1)`。CDS 评估器的 value accuracy 分母按 `value_label >= 0` 计数，不等于 raw action event 数，也不等于按 list 长度推出来的候选槽数量。
   - `verify-identity` 与 `validate-purchase` 按 `a/b/c` 展开；CDS 循环会计算带位置的 `action_name`，但实际调用仍传原始 `targets`，因此位置没有进入该模型的 action 标签。具体值标签有效性仍依赖所选 tokenizer 的分词、过滤和最多 100 token 的上下文窗口；本项目的字符串/marker 预筛不是官方 tokenizer 重放。

9. **固定版 leaf instructions 与动作菜单的边界样例：** 固定 revision [`guidelines.json`](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json) 的 `Pricing FAQ` 列出 Search FAQ、Pricing 类别和 Select Answer，并把免邮资格、隔夜配送价格列为问题示例（约 L552–L559）；`Policy FAQ` 列出 Search FAQ、Policy 类别和 Select Answer（约 L579–L586）。`Manage Shipping` 直接列出 Pull up Account、Shipping Status、Validate Purchase 和 Update Order（约 L407–L414）；`Status Shipping Question` 列出 Pull up Account、Ask the Oracle 和 Send Link（约 L252–L258）。`Reset Two-Factor Auth` 列出 Pull up Account、Enter Details 和 Send Link（约 L173–L180），而 `Make Password` 是相邻 `Recover Password` 子流程的 action（约 L164–L171）。
   - 这些文件可核对 leaf 任务说明、直接按钮和跨流程提及；它们没有定义本地每条原始 `targets[2]` 事件必须落在哪个菜单、是否允许会话中途切换子流程，或模型应推荐全部系统事件还是只推荐菜单按钮。因此，菜单与 dev 事件不一致需要按数据合同审阅，不能仅凭当前 leaf 菜单裁定为坏标签或放行规则。
   - 同一固定文件也包含可直接定位的局部分支：`Refund Status` 将“不接受状态”连到 `Notify Internal Team(manager)`，将“不接受支付方式”连到嵌套引用的 `Update Order(change method)`（约 L23–L30）；`Manage Pay Bill` 在金额未知时允许查询 `Subscription Status`，有金额后进入 `Enter Detail`（约 L477–L485）；`Manage Extension` 按会员资格分到延期成功或收集电话并通知 manager，其中 `Notify Internal Team` 是跨菜单引用（约 L487–L495）。
   - `Promo Code Invalid` 根据 Oracle 的 Yes/No 结果跳过或进入 Membership Privileges 分支；`Status Credit Missing` 也将 Yes/No 映射为不同的处理/沟通路径（约 L260–L268、L349–L358）。这些是 source-backed 条件和局部步骤，可作为待审候选边；源文件没有说明本地数据中这些边的执行结果、失败/重试语义或通用终止状态。

10. **ABCD CDS 的 BERT tokenizer 选择路径：** 固定 revision 的 [`run.sh`](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/run.sh)、[`utils/arguments.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/arguments.py) 与 [`utils/load.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/load.py)。
   - `run.sh` 的 CDS 命令显式设 `--model-type bert`；加载器通过 `BertTokenizer.from_pretrained('bert-base-uncased')` 获取 tokenizer，并将 ontology 中的非枚举字段标记加入词表。调用未给 Hugging Face `revision` 参数，所以仓库代码不能确定原作者训练当时取到的模型文件快照。
   - Hugging Face [`google-bert/bert-base-uncased` 的 revision `86b5e0934494bd15c9632b12f734a8a67f723594`](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)列有 `vocab.txt`；官方 [`transformers` v4.48.3 BERT tokenizer 实现](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/bert/tokenization_bert.py)提供对应的 `BertTokenizer` 实现。
   - 因而可构造一个固定 tokenizer 复放来检查 label mapper 的过滤、去重和上下文截断，但必须把 Transformers 版本、模型 revision、词表 hash 和 ontology 一起锁定。这个复放配置描述本地可复现路径，不证明其与作者当时原始环境完全一致。

## 对本地项目的影响

- 当前 baseline 的输入是目标事件之前的 `delexed` 对话和历史 speaker 标记，没有显式加载 Agent Guidelines 或结构化流程状态；目标只有 raw event 中的两个 next-step 类，并排除了 CDS 派生的 `end_conversation`。
- 因而当前结果回答的是一个窄问题：“给定对话前缀，猜测下一条数据记录是客服回复事件还是动作事件”。它不等于从政策角度判断什么动作合法、是否应补问、是否已完成或是否应结束。
- `scenario.flow/subflow` 虽可作监督标签或离线切片，但固定 README 将其标为 prompt 背后的 ground truth；用它做规则输入只能作为显式标记的 oracle 上限，不能混入端到端成绩。
- 16 条 dev 错例的人工检查只能形成待验证的输入/目标假设。缺少本地业务 owner 的政策裁定，不能把错分直接命名为标签错误或政策违规。
- 这些来源支持先冻结与客服建议用途相符的目标，再比较策略状态、guideline 检索与模型；它们不证明本地必须采用 SFT、规则或某种架构。
- 因此，动作任务应保留原始 action event 标签，并另外核对它与当前子流程指引菜单的关系。若目标是客服建议，应明确是预测任意下一条记录动作，还是在获准菜单中选择可建议动作；两者的标签空间与评估分母不能默认相同。
- raw 数据 target 没有 `end_conversation` 标签；固定版 CDS 在每段对话末尾派生一个终止样本。raw turn 的最后一位 speaker 不能直接等价于“业务已成功结束”，也不能用末轮类型替代满意度、解决状态或客服关闭授权。

**证据边界：** 外部来源界定了公开数据和作者实践中报告的机制；本地错例与指标仍以项目锁定数据和报告为准。没有真实企业授权数据、获批策略或试点，不能作生产效果结论。
