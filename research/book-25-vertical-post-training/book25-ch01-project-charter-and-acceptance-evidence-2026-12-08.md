# 第25册第一章：项目合同与验收设计证据（2026-12-08）

## 2026-12-28 · 为什么要同时记录动作和结果

[τ-bench 原论文](https://arxiv.org/abs/2406.12045)以操作后的数据库状态检验工具交互任务。第一章借用检查目标状态的思路，另行构造换色与回执丢失对照。权限尝试和顾客可见信息属于本书自行增加的判断，不是对该基准的复现或成绩报告。

## 研究问题与范围

- **研究问题：** 如何把“从通用模型训练成垂域客服模型”改写成可执行、可追溯、可分阶段验收的项目合同，并避免把 benchmark 标签、合成假设或单一准确率误称为业务效果。
- **读者与任务：** 会使用 Python、命令行和 JSON 的工程实践者；第一章需能让读者定义系统角色、输入/输出边界、评估面板、阶段门和真实运行证据。
- **检索日期与入口：** 2026-12-08；检索词包括 `ABCD Action-Based Conversations Dataset paper policy actions`、`Model Spec Evals rubric human review tone refusal`、`NIST AI RMF Measure traceable evaluation`、`Hugging Face Training Agents course post-training evaluation`。优先核对 ACL/作者论文、数据集作者仓库、NIST 官方文档、OpenAI 官方评测说明和 Hugging Face 官方课程仓库。
- **范围边界：** 本记录支持项目目标及验收的讲解，不构成业务政策批准、法律意见、生产安全认证或用户机器训练实测。

## 外部证据

### ABCD 适合作为流程任务起点，但不是企业生产合同

- ABCD 原论文介绍了 10,042 段人机客服对话、55 种 intent，以及受政策约束的多步动作序列；论文把任务动机与仅预测 slot/value 的对话任务区分开，指出客服动作需要同时处理客户诉求与业务流程约束。[NAACL 2021 原论文](https://aclanthology.org/2021.naacl-main.239/)
- 作者仓库 README 也把数据描述为 10K 以上的 human-to-human dialogues，并列出 next-step、action prediction 等标注任务。[ABCD 固定 revision README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)
- **能支持：** 选择多轮、流程动作与政策约束作为本项目的学习锚点；在固定 source revision 上做任务定义和标签复核。
- **不能支持：** 将数据标签直接解释为真实企业线上政策、真实用户分布或业务成功率。数据集是公开 benchmark，项目仍需独立定义人工客服建议任务及其行为合同。

### 验收面板应同时覆盖目标、风险、证据和测量边界

- NIST AI RMF 1.0 的 MEASURE 部分要求用定量、定性或混合方法分析、基准比较和监测风险；记录测试集、指标、工具、误差/不确定性与报告，并在背景、风险和影响变化时重新测量。[NIST AI RMF 1.0，MEASURE](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)
- **能支持：** 本项目按可观察行为拆分验收指标、记录适用测试条件与证据，避免只凭训练 loss 或单一总准确率作发布决定。
- **不能支持：** NIST 框架没有替本项目指定业务阈值，也不代表本项目获得了 NIST 认证或合规审查。

### 人设、拒答、澄清与安全行为可用明确 rubric 测量

- OpenAI Model Spec Evals 说明其行为评估覆盖语气/个性、对有害请求的拒答、澄清问题、敏感话题等；每个 prompt 配简短 rubric，作者说明样本和 rubric 由人工复核，并检查 grader 与人工判断的分歧。该页面还明确指出该评估集仍较小，早期版本偏简单且未充分覆盖对抗提示。[Introducing Model Spec Evals](https://openai.com/safety-alignment/model-spec-evals/)
- **能支持：** 人设、帮助性、安全、澄清和过度拒答应被写成可核对的评估维度；使用自动 judge 时需要 rubric 校验及分歧抽审。
- **不能支持：** 该评估集或其模型分数不能直接作为客服项目的标签、门槛或跨模型生产表现结论；其自身披露的覆盖限制也说明需要单独建立本项目难例和多语言切片。

### 按一个项目贯穿多种后训练方法具有实践教学先例

- Hugging Face 的 Training Agents 官方课程以 coding agent 为贯穿例子，按基础/轨迹、SFT、蒸馏、GRPO、RL 环境和最终项目展开，并列出可运行脚本和评估任务；截至本次查阅，仓库说明 Units 0–2 已发布、后续单元在制作中。[Training Agents 官方课程仓库](https://github.com/huggingface/training-agents-course)
- **能支持：** 以同一项目承载阶段练习、代码运行和评估，读者能跟踪项目状态变化。
- **不能支持：** 该课程范围不等于本册的完整技术清单，也不证明本项目某个后训练方法有效；本册还必须覆盖用户指定的偏好优化、安全、人设和其他登记方法。

## 对第一章的组织决定

1. 用“流程建议是否可用”而不是“模型能否说得流畅”定义项目目标；直接用户是人工客服，客户对话是输入来源，人工客服承担最终确认。
2. 将模型预测 benchmark 记录的 raw action event、复现固定版指南步骤、执行明示的合成政策假设、推荐已批准的业务动作区分为不同 `target_mode`。这些目标的标签与分数不能混用。
3. 把输出契约、人工责任、无副作用边界、任务能力、知识/政策、结构、流程、人设、安全、过度拒答、人工接管、资源和 lineage 写入验收面板。
4. 当前没有业务方给出的 SLA 或通过阈值。指标先固定为“测什么/如何报告”，具体门槛须有政策授权或明确标记为本项目实验阈值，不能伪装成行业事实。
5. 对每个方法支线保留真实运行证据、评测和迭代；分支可不晋级，但不能以主线模型已经够用为理由跳过覆盖台账中的方法。

## 当前项目证据提示

项目本地 `decision-record-contract-0.2` 明确区分 `raw_action_event`、`script_step_reproduction`、`challenge_policy_decision` 与尚未开放的 `approved_menu_recommendation`；合成挑战审核记录显示 9 条样本的规则仍待审核，相关候选参考资格门均关闭。第一章引用这些状态时必须标明它们是当前工程状态，不可写成已批准的业务真值。

## 2026-12-22 正文修订复核

- 复核 ABCD 原论文摘要与方法描述：公开数据含 10,042 段人机对话、55 种用户意图和受政策约束的多步动作序列；该数据是公开 benchmark，不能外推为企业生产日志或政策。来源：[ABCD 论文](https://aclanthology.org/2021.naacl-main.239/)。
- 复核 OpenAI Model Spec Evals 官方页面当前版本：评估集含 596 条 prompt，覆盖语气、有害请求拒答、澄清问题、敏感话题等，并公开评估代码；其自我披露的覆盖限制意味着不能直接充当本项目标签或门槛。来源：[Introducing Model Spec Evals](https://alignment.openai.com/model-spec-evals/)。
- 复核 NIST AI RMF Measure 页面与 1.0 文档：强调按用途选择度量、记录测试程序与指标、记录未测量风险并在系统或上下文变化后重新评估；框架不提供本项目业务阈值或认证结论。来源：[NIST AI RMF Measure](https://airc.nist.gov/airmf-resources/playbook/measure/)、[NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)。
