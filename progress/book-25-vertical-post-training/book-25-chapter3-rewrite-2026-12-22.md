# 第25册第三章正文重写（2026-12-22）

## 任务与模式

- 用户确认第二章后进入第三章；采用模块 02 主题思想不变重写，保留 02a 章标题和 3.1–3.6 结构。
- 读取第三章有效章纲、旧正文与既有研究记录，本轮联网复核 OWASP LLM01:2026 Prompt Injection 页面；复核记录追加到 research/book-25-vertical-post-training/book25-ch03-task-behavior-contract-evidence-2026-12-08.md。

## 主要改写

- 开头承接第二章数据审计，提出“模型究竟要学会什么”的核心问题；用退货对话示例和零金额冲突示例解释六条轨道各自的标签来源与不可混用性，不再把待审数量、样本身份编号等进度状态堆进正文。
- 3.1 用表格列六条目标轨道的关键问题与参考来源；说明 raw_action_event、guideline 复现、合成政策与获批菜单的区别，以及 assistant/public response 与 retrieve_utterance 排序任务的差别。
- 3.2 介绍样本身份、决策合同、可见输入、监督/参考、事实来源五组字段；用“前一流程核验成功但无 verified_at”的例子说明来源缺失，解释动作历史与当前输入的边界及输入合同版本升级。
- 3.3 把动作名合法性与流程允许分离，列出动作字段/前置/顺序/重试/转交等合同内容；解释 ABCD guidelines/kb/ontology 的分工与数据动作/指引不对齐，保留 raw event、固定指引、合成政策、已审批业务合同四层来源表；用 amount_due 与 requested_payment_amount 的改口例子说明语义粒度，强调模型不能自评政策通过。
- 3.4 区分公开消费者助手与内部客服助手角色合同，说明五个可观察行为维度及“稳定角色习惯 vs 单次用户偏好/资料”的边界。
- 3.5 基于 OWASP 2026 提示注入与敏感信息披露风险构建六类风险面/期望行为/评估结果表；强调提示词不能替代应用层权限、schema、输出处理和人工确认；NIST Profile 仅作治理参考，安全不能用单一分数或未经语言验证的全球结论替代。
- 3.6 汇总任务合同、公开消费者合同、角色卡、安全政策和决策记录契约五个入口，保留未审批政策/状态机/消费者目标等未决项；结尾衔接第四章基线与错误地图。
- 正文移除了大量内部报告路径、样本身份清单和待审数量，保留必要的版本化合同入口。

## 验证与遗留

- 本地链接 5 处均存在；无代码围栏和公式；标题与有效 02a 一致；git diff --check 通过。
- 未改其他章节；下一章待用户确认后继续。

## 英文术语补中文释义（2026-12-23）

- 用户要求：完整阅读全文，不要只看局部；文中英文尽可能附中文翻译。
- 处理：重读完整第三章后，为六条轨道的 technical identifier、动作名、字段名和英文术语在正文/表内补充中文释义，包括 pull-up-account（调出账户）、validate-purchase（核验购买）、offer-refund（发起退款）、record-reason（记录原因）、raw_action_event（原始动作事件）、script_step_reproduction（指引步骤复现）、challenge_policy_decision（挑战政策决策）、approved_menu_recommendation（已审批菜单建议）、assistant_behavioral_response（内部助手行为回复）、public_consumer_response（公开消费者回复）、retrieve_utterance（候选回复检索）、revision、action target、split、gold、agent-only、profile、ontology、mock、delexed、original、token、system prompt、schema、benchmark、rubric、SFT、RLAIF、OWASP、NIST、Prompt Injection 等。
- 标题按 02a 保持原样（3.1、3.2 标题不改）；释义放正文。

## 同步给第一、二章补英文中文释义（2026-12-23）

- 用户要求把前两章的英文也加上中文翻译。
- 完整重读第一章、第二章，为数据/任务/评估术语和字段名补充中文释义：ABCD 全称、train/dev/test、flow/subflow、take_action、retrieve_utterance、end_conversation、verify-identity、validate-purchase、offer-refund、record-reason、pull-up-account、subscription-status、guide 步骤名、Gold、六条轨道名、benchmark、gold、mock/sandbox/oracle、SFT/LoRA、checkpoint/adapter、TF-IDF/LinearSVC、dev/test、NIST AI RMF/MEASURE、Model Spec Evals、manifest/source/runtime manifest、commit、revision、split、JSON、SHA-256、README/LICENSE/MIT/Software、convo_id/scenario/original/delexed/speaker/text/turn_count/targets/candidates、sample_id、CDS、value mapper/token/tokenizer/ignore_index、lineage、schema、DVC 等。
- 未改动任何 02a 小节标题；git diff --check 通过。

## 第一章列全 ABCD 流程、子流程与动作清单（2026-12-23）

- 用户要求：在第一章把 ABCD 的 10 类业务流程、55 种子流程/意图、30 个客服动作全部列出并加中文翻译。
- 从固定版 ontology.json（data/ontology.json）读取清单，在第一章 ABCD 数据介绍后新增三张表：10 类 flow 中英对照；按所属 flow 分组的 55 个 subflow 中英；按 kb_query/interaction/faq_policy 分组的 30 个 action 中英。中文为阅读辅助翻译，不作为官方本体标签。

## 2026-12-26 · 第三章任务轨道与顺序对照

以退靴咨询贯穿六条轨道，补入可运行的顺序对照和章末追问。沿用第二章重建的 dev，实跑 audit_intent_action_contracts.py；3,684 → 2,781 → 2,411 行。与工程报告相比仅 dev_samples_sha256、manifest_sha256 不同，审核矩阵逐字节一致。不是模型分数，不授予菜单使用资格。
