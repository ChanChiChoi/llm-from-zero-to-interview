# 第十七章：RLAIF 与 Constitutional AI 研究记录（2026-12-09）

## 研究范围

用于给第25册第十七章定实操边界：区分原则驱动的 critique/revision、AI 偏好数据、以 AI feedback 训练 Reward Model 后做策略更新，以及 rollout 时由 judge 在线评分等路径。此记录核对公开论文，不是本地 judge 质量、训练效果或安全通过证据。

## 主要来源与核对结果

### Constitutional AI: Harmlessness from AI Feedback

- 来源：Bai et al., [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)；[HTML 正文](https://arxiv.org/html/2212.08073)。
- 流程事实：论文分为两个阶段。监督阶段从模型自我批评与修订生成监督目标并作 SFT；AI-feedback 阶段生成回答比较，训练 preference model，再以 RL 优化策略。因此 critique/revision 和 AI preference 是不同监督任务，不应把“Constitutional AI”缩成一个 judge prompt。
- 评估边界：论文讨论有害性与 evasiveness 的权衡。自我批评与原则修订也依赖模型读懂原则、识别证据和修订正确性；不能据论文中的特定模型、数据和 rubric 推断本项目 0.5B judge 可靠。
- 对本项目的推论：原则应绑定版本，批评和修订保留为待审草稿；通过的 revision 需先人工审核，再单独准备为响应型 SFT target。该工程准入设计是本项目选择，不是论文声称的通用阈值。

### RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback

- 来源：Lee et al., [arXiv:2309.00267](https://arxiv.org/abs/2309.00267)。
- 方法边界：论文讨论以 LLM 生成偏好标签来训练 preference model，再用于 RL 的路径，也研究由 LLM 直接提供 reward/feedback 的 direct-RLAIF。直接 judge 打分省去单独 reward-model 训练步骤，但需要在反馈调用时运行 judge；因此“偏好由 AI 生成”本身不决定下游是 PPO、DPO 还是在线 judge 奖励。
- 偏差检查：论文报告候选呈现顺序会影响 LLM judge，采用交换 A/B 位置并聚合结果来检查/缓解位置偏差。论文观察来自特定模型、任务与提示；其中小 judge 的固定位置偏好比例不能外推为其他模型或本项目的预期值。
- 对本项目的推论：候选对要保留原始顺序、交换顺序及两次判断；不稳定、拒判、政策缺口和安全关键分歧应进入人工复核，不因一个 judge 分数高就自动晋级。

### RLAIF 论文的位置交换数值及其范围

- 来源：Lee et al., [论文 PDF 附录 B，页 14](https://arxiv.org/pdf/2309.00267#page=14)，对应 Table 4。
- 测量定义：对同一摘要偏好 pair 做两次推理，第二次交换候选顺序；如果两次都选中相同展示位置（position 1/2），计入 “% Same Position Preferred”。这是位置偏差诊断，不是人类偏好准确率。
- 结果：PaLM 2 L 为 18%，PaLM 2 S 为 21%，PaLM 2 XS 为 56%。论文使用 summarization task 的 `Detailed + CoT 0-shot` 提示分析；作者还报告不同模型尺寸在该设置下的位置偏好方向不同。不能将这组比例泛化到不同任务、judge 或提示，也不能将它们当作本项目的上线/数据准入阈值。
- 本地实现映射：当前 AI judge 对每对样本以 greedy decoding 分别跑 forward/reversed 两次。manifest 分别记录 `same_display_position_rate` 与 `same_candidate_consistency_rate`，只按两次均为 A/B 的 pair 统计；不稳定、tie、abstain、critical-failure 或 parse error 不产出偏好 target。实现目前输出离散决定，没有论文中的 token-level preference probability/soft label；两类实现不能混称。

### Specific versus General Principles for Constitutional AI

- 来源：Huang et al., [arXiv:2310.13798](https://arxiv.org/abs/2310.13798)。
- 用途：比较原则具体程度如何影响原则驱动的评判/修订任务，为“原则要能操作、同时避免空泛”提供研究背景。结论受作者模型和实验设置限制，不能直接给出本项目原则应有的长度、条数或通用优先级。
- 对本项目的推论：原则文档应为每条规则写出适用条件、可观察判据、严重失败例与相邻良性样本；具体性是否降低漏检且不增加过度拒绝，需要本地盲审数据验证。

## 项目应用边界

本项目 constitution v0.1 是从角色卡、安全行为政策草案和响应 rubric 推导出的个人工程实验输入，不是企业审批的全球服务政策。统一 RLAIF 标签格式时仍需保留 `feedback_source`、constitution/rubric hash、judge 模型/模板/顺序、人工校准状态和 family split。任何共识率门槛需由样本量、风险等级和本地人工审计制定；本记录不提供可直接照抄的百分比标准。

### AI preference 下游的数据目标和 trainer 合同

- 来源：Lee et al. [RLAIF 论文 §2.2.1–2.2.2](https://arxiv.org/html/2309.00267)；Hugging Face [TRL v1.19.0 RewardTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/reward_trainer) 与[数据格式说明](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)。
- 论文路线：canonical RLAIF 先用 LLM 生成 preference，再训练 RM 并用 RM 给策略 rollout 打 reward；论文采用 soft preference label（示例 `[0.6, 0.4]`）在 RM scores 的 softmax 上做交叉熵。direct-RLAIF 则在 RL rollout 阶段直接调用 LLM；该论文把它与“离线 LLM 偏好标签→RM”区分开。
- 固定 trainer 合同：TRL v1.19.0 `RewardTrainer` 接受 conversational preference 格式，显式 prompt 可与 assistant `chosen`/`rejected` 分列；其文档描述的是把被选/未选回答变成 pairwise RM 目标。TRL 的这个数据结构本身不编码反馈来自人工还是 AI，来源合同由项目 manifest/行级 metadata 负责。
- 实现差异：本项目的 AI judge 当前对顺序稳定样本输出离散 chosen/rejected，并未产生概率标签。因此它是 hard-label 的 AI-preference RM 教学支线，不是论文 soft-label RM 目标的逐项复现。不得据此声称比较过 soft-label 与 hard-label 的本地效果。
- 工程推论：AI label 导出后需独立保留 `feedback_source=ai_preference`、AI run/profile、独立人工校准报告、逐样本人审和 source manifest。RM 验收优先用不参与 AI 标签筛选/训练的人工 preference family；Reward 分数仍是待检验 proxy。

### TRL RLOO 异步 reward 与在线 judge 接口

- 来源：Hugging Face [TRL v1.19.0 RLOO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/rloo_trainer) 的 custom reward 与 asynchronous reward 章节；固定版本 [RLOO trainer source at v1.19.0](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/rloo_trainer.py)。
- 官方接口事实：RLOO custom reward callable 可以声明为 `async def`，以 `prompts`、`completions` 和额外列（由 `**kwargs` 接收）作为输入并返回 reward 列表。官方示例指出，异步形式适用于慢 I/O，例如远程服务调用；Trainer 可并发执行多个异步 reward functions。该说明支持 API 设计判断，不证明任意 callback、服务延迟或版本组合均能在本地机器正常运行。
- 论文与工程评分差异：RLAIF 论文 direct-RLAIF §2.2.2 提示 judge 对回答给出 1–10 分，计算各分数字 token 的概率并归一化为分布，取期望后映射到 `[-1, 1]`。项目代码使用 JSON 离散 `0/1/2` 总体分和独立 `critical_failure`，映射到 `0/0.5/1` 或 `-1`；这是更便于审计的教学工程变体，不能称为论文 token-probability reward 的复现，也不能从 paper 指标推断该映射的训练效果。
- 校准口径边界：项目人工 rubric 对每条样本列出适用维度并分别打分，direct judge 只返回一个全局总体分，且 RLOO prompt-only pool 当前不携带 `evaluation_dimensions`。因此用该样本人类维度分的均值与 judge 总体分比较，只能做误差诊断；舍入后一致率不能解释为标签等价。关键失败需分开对照，人工评分分歧也应保留，不能让总体分数掩盖边界漏检。
- 证据状态：接口能力为固定版本的官方文档/source-backed；论文评分方式为 source-backed；具体项目映射、endpoint、profile、校准审计及 callback 的运行稳定性、时延、显存、质量和 reward hacking 风险均尚无本地实验结果。
