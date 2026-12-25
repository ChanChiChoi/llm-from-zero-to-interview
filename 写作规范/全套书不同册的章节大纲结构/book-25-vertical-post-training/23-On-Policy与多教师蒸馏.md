# 第二十三章：让学生在自己的输出上接受教师反馈

本章现有组织覆盖单教师 on-policy GKD、MiniLLM 序列级 reverse-KL、领域 RL 教师构造、MOPD 的两种蒸馏实现、一般多教师路由审计与统一行为评估。结构只反映当前发现的项目工作量，不限制后续拆章、并章或重排。MiniLLM 分支已有项目本地训练路径，但仍需人工数据准入、目标容器执行和盲评结果。

## 23.1 固定示范中的分布错位如何暴露为项目问题

- 用客服合成挑战说明 offline response/logit KD 的干净前缀与当前学生实际走出的回复前缀不同；明确 on-policy 改变的是监督状态来源，不能保证教师更正确或训练一定有效。
- 对照第22章教师答案序列 KD、固定人工前缀全词表 KL、教师 rejection-SFT；解释学生已经生成偏差内容后教师如何在该状态上反馈。
- 写明学生 rollout、teacher/student 条件前缀、监督 token mask、student-only update 和 update 后重新采样的工程循环；区别当前策略新 rollout 与重复使用旧候选。

## 23.2 先锁住 prompt、rollout 与 tokenizer 合同

- 只从获准 synthetic train manifest 读 `messages[:-1]` 作为 prompt，不读取末尾人工 target 作 rollout 输入，也不训练 dev/holdout。
- 固定采样温度、top-k/top-p、最大新 token、chat template、stop token 与种子；MOPD student rollout 显式禁用 top-k 截断。报告自然停止、长度截断和跳过的超长 prompt，不静默截去 system/历史上下文。
- 逐一核对 student 与 routed teacher 的 token-to-ID、tokenizer backend、chat template、special token 和 output vocab；不兼容时停止 token-level KD。
- 记录 prompt/data hash、student revision/adapter、teacher revision/adapter、rollout token IDs、生成文本与训练更新号；对话内容仅落在仓库外运行目录。

## 23.3 运行 on-policy GKD 并比较 divergence

- 用 sampled completion token 上的教师/学生全词表分布计算 forward KL、reverse KL 或 JSD；解释 loss temperature、rollout sampling temperature 与学生离散采样梯度边界。
- 用小规模真实优化循环展开梯度累积、LoRA/full student 更新、OOM 预算和可复核报告；教师冻结，更新只作用于学生。
- 每种 divergence 从相同初始化、approved prompt 族、生成预算和 dev rubric 开始；训练 token loss 只作诊断，不作行为分数。
- 单独记录 GKD 的 completion-token 归一化，保持第22章的固定前缀蒸馏分支边界；若后续选用 TRL GKDTrainer，再按目标容器固定版本比较接口。

## 23.4 MiniLLM：把完整回答的反向 KL 转为学生策略更新

- 按 [MiniLLM ICLR 2024 论文](https://arxiv.org/html/2306.08543)说明 sequence-level reverse KL 与 GKD reverse-KL 的区别：完整回答分布目标、学生前缀、teacher/student log-ratio、future return 和 policy-gradient credit assignment。
- 讲清单步分解中的全词表 conditional reverse-KL 梯度与后续 sampled-return surrogate；强调日志里的局部 KL 和 surrogate 不是精确计算出的整条序列 KL。
- 使用相同获准 response-SFT adapter 初始化，比较 GKD reverse-KL、MiniLLM student-only sampling（alpha=0）和 teacher-mixed sampling（alpha=0.2）；固定 prompt IDs、seed、更新数、生成长度与同一 dev/盲评 rubric。
- 记录 teacher-mixed token 采样、局部 `q(token)/mixture(token)` 重要性权重、future-return 长度归一化、policy-ratio clipping、rollout 长度/重复、EOS、工具调用/结构行为、安全/过拒绝、耗时和 peak memory。teacher-mix 0.2 来自论文设置，仅为候选起点。
- 说明 MiniLLM 单卡适配的边界：TRL 实验 trainer 已移除且存在历史实现缺陷；本地 runner 不使用该依赖，采用完整前缀双模型 forward 生成，因此吞吐较低；不加论文可选预训练语料 LM regularizer，不做多轮 replay。通过[研究证据](../../../research/book-25-vertical-post-training/book25-ch23-minillm-evidence-2026-12-17.md)记录版本、原始实现和未复现边界。
- 依据实际 rollout 是否重复/短答、loss/局部 KL 与行为评分差异，决定是否补 plain-text regularizer、做 teacher-mix/长度归一化消融、拆分小节或增章；当前组织仍是工作地图。

## 23.5 多教师 on-policy 蒸馏：把领域 RL 教师合到同一个学生

- 按 [Multi-Teacher On-Policy Distillation（arXiv:2606.30406）](https://arxiv.org/html/2606.30406v1)说明三阶段项目链：共同 SFT 起点、各领域独立 RL teacher、从共同 SFT 起点启动的 on-policy student 与按 prompt domain 分发教师反馈。
- 在第14章 PPO-RLHF prompt pool 上增加按已批准 `challenge_family_id` 筛领域数据的入口；每位教师独立训练并保存 common SFT artifact hash、source report hash、prompt families、artifact inventory 与 pilot 状态。
- 解释 reverse-KL 目标的 sampled-token policy-gradient 形式：`sg(log p_teacher - log p_student)` 作为优势、双边 clipping、每轨迹 token mean；代码默认 `A_max=5`，该值不是本客服项目的已验证最优值。
- 解释 corrected top-k generalized-KL：使用教师 top-k token 的完整词表归一化概率，保留 `-p_student+p_teacher` 修正项，不对 top-k 截断分布重归一；默认 `k=64` 只作为可复核起点。
- 从相同项目 SFT adapter 启动学生和所有 RL teacher；preflight 必须核验 hash、base/revision、模型 lineage、训练/路由 family 和 artifact inventory。pilot 允许方法流程演练，但不能晋级或外推安全/业务收益。
- 对比 PG 与 top-k 的梯度信号、每步耗时、显存、教师 load 与分领域 dev 结果；小型单卡同步载入实现不声称复制论文异步 teacher-prefill 服务性能。
- 第5册第17章也使用 MOPD 缩写表示另一种 Multi-Rollout On-Policy Distillation；正文、索引和研究记录必须给出完整名称或论文标识，避免缩写冲突。

## 23.6 多教师：先路由，再问路由是否可信

- 保留一般 family-routing baseline：不同模型或同基座真实训练的 adapter 按审核 `challenge_family_id` 分流；允许按数据比例或均匀路由，记录调用、加载、教师/挑战族覆盖和冲突。
- 多教师必须是不同权重身份；单纯改变 system prompt 不算独立教师。师生 tokenizer 和输出维度不兼容时停止 full-vocab 蒸馏。
- 按教师/挑战族读取行为评测、知识/流程正确、安全/过度拒答、人设、人审一致性与回归，不从 divergence 或 teacher entropy 推断教师正确。
- 明确静态 family routing 与 answer-verified per-sample teacher eligibility、multi-rollout/self-anchor/EMA teacher 研究算法的差异；新增 verifier 或人审信号后再判断是否拆节/增章。

## 23.7 对照离线蒸馏、成本与行为泛化

- 与第22章 sequence/logit KD、teacher rejection-SFT，以及 GKD/MOPD 候选从共同学生起点、同一 prompt family 和评估协议对照；记录 rollout、teacher calls、token、模型切换、load time、运行时、峰值显存和行为指标。
- 用同一个冻结 dev prompt 和 rubric 评测 GKD、MOPD policy-gradient 与 MOPD top-k 学生，也评测共同 SFT 起点及各领域 PPO-RLHF teacher；按对应 `challenge_family_id` 报告结构输出、流程/知识正确、帮助性、安全/过度拒答、人设、自然停止和跨族表现。归一化比例仅在 teacher 对应域有正提升且分母足够时计算。
- 比较策略冻结后才开启 holdout；给出保留/丢弃检查点的决策和回退位置。训练失败、tokenizer 阻塞或目标机 OOM 不能算方法已覆盖。
- 收到目标容器和人工评估结果后，再决定是否把 MOPD 拆章、并入 PPO 章节，或重排当前内容；现有章内目录不是固定标准。
