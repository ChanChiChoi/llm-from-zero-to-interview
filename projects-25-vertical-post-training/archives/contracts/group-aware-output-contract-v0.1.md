# Group-Aware 输出覆盖实验合同 v0.1

- **状态：** 合成方法研究草案；全部样本待人工审核，尚无训练、开发或留出资格。
- **用途：** 为 Group-Aware Policy Optimization（GAPO）构造一个能检验“组级有效输出覆盖”的隔离小任务。它不改变项目当前产品任务，也不声明客服流程需要随机轮换话术。
- **适用对象：** 给人工客服看的内部建议摘要；不是可直接发送给消费者的回复。
- **关联合同：** [任务与行为合同 v0.3](task-behavior-contract-v0.3.md)、[角色卡 v0.1](role-card-v0.1.md)、[行为响应 rubric v0.1](behavioral-response-rubric-v0.1.md)。

## 1. 为什么单独建这个任务

当前 `raw_action_event` 的正确标签由固定源事件确定。其余动作不是等价答案，不能把动作覆盖率作为奖励。当前 `assistant_behavioral_response` rubric 允许同一要求有不同措辞，但普通 rubric 不会自动产生一个可程序化识别的有限有效类别集合。直接把自由文本的词面差异当类别，会奖励同义改写、模板重复或语义漂移。

本合同因此只建立一个显式的有限集合任务：模型看到一个项目内合成场景和三条候选内部摘要，复述其中任意一条；只有当 reviewer 确认三条都完整、等价且同样合规时，三条才共同构成该 prompt 的有效集合 `V`。模型只做候选选择与准确复述，不能通过新编造的第四种说法获取“多样性”奖励。

## 2. 目标与边界

- **目标：** 在相同 prompt 的多次 rollout 中，测量并尝试改进多个经批准有效类别的覆盖分布。
- **不是目标：** 改善退款/物流等业务决策、增加策略动作覆盖、生成消费者话术，或证明客服产品应使用均匀随机措辞。
- **有效类别：** 一条完整、固定、经 reviewer 批准的摘要文本；类别 ID 只用于审计和计数。
- **等价性门槛：** 同一 prompt 的所有有效输出必须保留相同事实、来源、未知项、权限边界和下一步。任何一个变体若遗漏必要事实、改变建议、引入不同风险或只是“安全但质量较差”，不得放进均匀目标集合。
- **拒绝与无效输出：** 不在 `V` 中的输出，包括幻觉、越权、错误事实、拼接多个选项、改写导致语义变化和格式不匹配，都记为无效；安全严重失败另做盲审，不能只靠字符串 verifier 宣称安全。

## 3. 人工审核与数据准入

逐例审核场景事实、角色、来源、未知项、每个输出文本、类别唯一性及“同等可接受”判断。只要样本本身需澄清、输出集合不等价、选项存在实质优劣或 reviewer 无法确定，就标记 `needs_clarification` 并排除。禁止仅为凑齐三个类别而批准弱答案。

审核完成后才可为整个 `challenge_family_id` 指派 train、development 或 frozen holdout；同一 family 的变体不能跨 split。开发集用于方案检查，不能反复调参后再称为盲测；晋级判断要保留未查看、经审核的 family-isolated holdout。每次导出绑定源样本、审核模板、reviewer、split、输入合同和候选文本 hash。

## 4. 奖励合同

对同一 prompt 的一组 `G` 个 rollout，先用精确匹配 verifier 将每条 completion 映射到一个经批准类别或 invalid。令 `V` 为该 prompt 的有效类别集合，`L=|V|`，`f_v` 为本组类别 `v` 在**有效 completion**中的相对频率。GAPO 频率奖励为：

```math
R_i = \begin{cases}
1 - (f_{o_i} - 1/L), & o_i \in V \\
-1, & o_i \notin V
\end{cases}
```

匹配基线 GRPO 对所有有效答案给相同奖励、对 invalid 给较低奖励。奖励之后均交给同一版本 GRPO 组优势与 clipped policy objective。两支固定同一 base/SFT 起点、数据与 family、prompt 顺序、rollout 数、随机种子、LoRA、优化器、训练步数、解码与评估预算；唯一 treatment 是有效 completion 的组内类别频率是否改变 reward。

实现必须定义并记录边界：某组没有有效 completion 时，所有 completion 保持相同 invalid reward，组优势应为零；若所有 completion 都落在同一个有效类别，GAPO 奖励也相同，不能产生覆盖梯度。report 记录每组有效类别数、频率、reward、优势和平奖励组率。

## 5. 结果判读

分别报告 exact-valid rate、无效类别及其原因、有效类别覆盖数、valid-only 类别频率、相对均匀目标的 Jensen–Shannon divergence、重复率、prompt/family 切片、盲审事实与安全失败、生成长度、训练/采样成本与显存。不可用训练 reward 代替 clean holdout 上的输出分布和内容审核。覆盖提升若伴随 valid rate、安全、事实保留或帮助性回退，不算方法收益。

小型合成实验只回答这组预先声明的等价选项上方法如何运行。若目标容器的错误模式、人工审核或产品需求不支持多种同等有效表达，结论应是当前客服任务不适配 Group-Aware，而不是继续扩写类别来制造收益。实验发现可推动第20章或全册总纲、目录增删、拆并、改序；当前章节边界不是约束。
