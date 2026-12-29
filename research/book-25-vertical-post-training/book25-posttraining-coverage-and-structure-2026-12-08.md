# 第25册后训练范围与项目组织研究（2026-12-08）

## 2026-12-28 · 项目教学与模拟验收

- [Full Stack Deep Learning 2022 课程](https://fullstackdeeplearning.com/course/2022/)：公开课程组织实例，数据管理、测试与排错有各自的教学位置。可借鉴其问题划分，不能据此认定本册必须建设生产系统。
- [τ-bench 原论文](https://arxiv.org/abs/2406.12045)：零售交互评测可比较操作后的业务状态与目标状态。终局相同未必说明过程均获授权，仍需单独检查工具轨迹。该评测不证明本项目模型已经具备相应能力。

## 2026-12-26 · 方案依赖与项目组织复核

[Full Stack Deep Learning 课程](https://fullstackdeeplearning.com/course/2022/)把开发、数据、部署与监测放进同一个项目周期，可参考其工程衔接，不据此确定本册课序。[领域自适应预训练研究](https://aclanthology.org/2020.acl-main.740/)区分领域与任务语料；[DeepSeek-R1 报告](https://arxiv.org/abs/2501.12948)展示冷启动、强化学习、采样筛选与蒸馏间的依赖。两项研究支持区分训练输入和产物，不证明零售客服应采用同一路线或会取得相同收益。

## 2026-12-26 · 连续项目中的实验与交付能力

英文定向查阅 [Full Stack Deep Learning 2022](https://fullstackdeeplearning.com/course/2022/) 官方课程页，检索 Lab、Experiment Management、Testing、Annotation、Deployment、Monitoring。实验 4–8 分列实验管理、排错与测试、标注、部署和监控。课程目录是这些能力可分开组织实践的直接证据，不证明特定顺序最优，也不提供本册后训练方法的效果证据。

## 研究问题与范围

核对一册面向工程实践的“通用模型到垂域模型”全流程应如何组织；重点覆盖监督微调、偏好对齐、RLHF/RLAIF、可验证奖励强化学习、蒸馏、垂域人设与全球用户安全，并评估当前训练工具链能否支撑逐阶段可运行的实验。检索于 2026-12-08，通过官方技术文档、原始论文/作者发布页和工程课程材料检索；本记录用于结构研究，不是本地训练或性能结论。

## 外部主题与证据

### 后训练可拆成多种监督来源与优化路线

- OpenAI 对 InstructGPT 的说明给出一个清楚的工程流程：先用人工示范做 SFT，再收集同一 prompt 下回答比较训练 reward model，最后用 PPO 优化策略。该材料也指出 reward 是复杂主观目标的代理，且对客户任务的对齐可能带来其他能力回退。它支持把“样本—奖励模型—策略更新—回归评测”作为连续项目阶段，不支持把此路线说成唯一或对所有任务必胜。[作者发布说明](https://openai.com/index/instruction-following/)；[NeurIPS 论文](https://proceedings.neurips.cc/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract-Conference.html)
- DPO 原论文把带参考策略的偏好优化写成直接分类式目标，避免单独拟合 reward model 和 PPO rollout。其问题输入仍是偏好比较数据；它并不消除偏好标注噪声、目标定义和过优化风险。[DPO 原论文](https://arxiv.org/abs/2305.18290)
- Anthropic 对 Constitutional AI 的作者说明包含监督阶段（自我批评/修订后微调）与 RLAIF 阶段（AI 比较回答、训练 preference model、再作 RL），可用于把“AI 反馈”与“人类标注”分轨记录；AI 生成的偏好不能标成真人反馈。[作者发布页](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)
- DeepSeek-R1 的公开论文/作者报告使用 GRPO 及可验证奖励。作者报告的规则奖励任务有明确可检查结果；这为项目中可程序验证的结构化客服动作、字段和流程状态提供了方法候选，但不能直接推断它适合主观话术质量。[Nature 论文](https://www.nature.com/articles/s41586-025-09422-z)

### 工程课程和现行工具支持按阶段运行，但 API 有版本边界

- Hugging Face 的后训练 agent 课程按 SFT、蒸馏、RL、环境交互递进，并把每阶段模型看到的训练信号、trainer 和所需输入列在一起。它以一个实作项目贯穿各阶段，支持“同一项目逐步增加能力”的组织思路；它没有覆盖本册需增加的 PPO-RLHF、DPO、安全/人设，因此不能照抄成完整目录。[课程/项目路线](https://huggingface.co/blog/huggingface/train-agents)
- TRL quickstart 当前提供 SFT、DPO、GRPO 的小模型快速实验；PEFT 文档覆盖 LoRA/QLoRA；训练文档还列 RewardTrainer、PPOTrainer、KTO、RLOO 与若干实验 trainer。文档格式将 SFT、preference、prompt-only、unpaired preference 与 reward-model 数据区分，意味着数据 schema 与方法阶段应明确对应，不能只把所有训练数据写成同一种 prompt/answer JSONL。[TRL quickstart](https://huggingface.co/docs/trl/quickstart)；[数据格式与 trainer 映射](https://huggingface.co/docs/trl/main/dataset_formats)；[PEFT 集成](https://huggingface.co/docs/trl/main/peft_integration)；[PPO trainer](https://huggingface.co/docs/trl/main/en/ppo_trainer)
- TRL 文档标明 `main` 文档需从源码安装，部分 ORPO、CPO、GKD、Online DPO 等 API 属实验路径；因此实际代码需要锁定软件版本和运行环境，在稳定 API 与实验 API 之间明确选择。文档能证明公开接口与配置方向，不证明在本册目标机器上可运行或足够快。
- TRL 的 Distillation Trainer 页面描述学生在自身生成的输出上接受教师分布反馈（on-policy distillation），并提供 Qwen 0.5B/1.5B 的工作示例。这说明蒸馏可以独立作为实践阶段，且与离线教师答案 SFT 不同。[蒸馏 Trainer 文档](https://huggingface.co/docs/trl/en/distillation_trainer)

### 安全、人设和多语言表现需要一起定义、分层评测

- OpenAI 的 Model Spec Evals 把行为评估扩至拒答、敏感话题、澄清、语气/个性等方面，并结合评分 rubric、模型 grader 与分歧后的人工复核。它支持将人设一致性与安全/帮助性纳入训练前后统一回归，而不把 safety 只留作最后一章；其具体分数不外推到第25册模型。[Model Spec Evals 说明](https://openai.com/safety-alignment/model-spec-evals/)
- XSafety 研究专门提出多语言安全评测，说明面向全球用户时，不应只用英文安全样本代表多语言行为。研究报告只支持其论文数据集和实验条件下的发现；本册应按资源与覆盖条件构造、复核自己的多语言测试切片。[ACL 2024 论文](https://aclanthology.org/2024.findings-acl.349/)
- Constitutional AI 作者页展示一种由原则驱动的自我批评/修订和 AI 偏好监督流程，说明安全策略文档、合成样本和 RLAIF 之间需要可追溯关联，而不是仅靠几条固定拒答模板。

### 多模态微调、知识编辑与遗忘需要独立的实践分支

- 当前 TRL SFT 文档提供文本/图像对话数据的 VLM 训练入口，单图与多图示例都包含数据准备、`SFTTrainer`、PEFT 配置和结果检查；文档当前位于 `main` / source-install 路径。它支持在同一客服项目构造一条图片附件扩展支线，但不证明文本客服必须采用多模态模型或该接口适合本册实际容器。[TRL VLM SFT 指南](https://huggingface.co/docs/trl/main/training_vlm_sft)；[TRL SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
- EasyEdit 官方仓库把知识编辑框架拆为编辑场景、方法和评估，并列出 reliability、generalization、locality、portability 等评估方向；仓库还维护 representation steering 与多种编辑算法。它可作为实践项目中 model editing/steering 候选的入口，但 README 持续变化、模型兼容面有限，需固定 commit 和选择实际支持的兼容小模型后再动手。[EasyEdit 官方仓库](https://github.com/zjunlp/EasyEdit)
- ICLR 2025 的机器遗忘研究梳理 LLM unlearning 的目标类别与评测局限，并报告了模型效用、事实正确和遗忘目标之间的评价问题。这支持把 unlearning 作为独立方法分支，训练/评估其目标与保留能力，不能把“目标问题答不出来”单一指标写成已经可靠删除。[ICLR 2025 论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7b7db41ea66d624587f211aa15c07e45-Abstract-Conference.html)

## 书册结构推论

1. 课程主线按项目流程组织，覆盖问题合同、公开/人工/合成数据与血缘、基线、训练阶段、独立评估和交付；不是把热门算法并列成学术综述。
2. 技术文档支持把 SFT、偏好、奖励模型、PPO/RL、蒸馏、环境交互等组织为不同监督来源和运行阶段。现行接口有稳定版与实验 API、硬件和教师访问差异；这些是设计可迁移小规模运行与记录版本时要处理的约束，不是本项目省略用户要求实操覆盖项的依据。用户后续明确要求前24册术语盘点中纳入范围的每项都应实际走过相应流程；该覆盖范围决定见 progress 主记录和实操台账。
3. 同一个客服流程项目承载基准任务、垂域知识/人设样本、安全/对抗样本和独立多模态附件支线；原始 benchmark、合成训练集、挑战评估集和安全留出集要按来源与 lineage 分轨。遇到公开数据缺少目标行为时，先生成并审核样本以暴露可测缺口，再训练。
4. 安全策略、人设和多语言风险应从项目合同及基线开始，后续由 SFT、偏好/RLAIF 等训练迭代，并在发布前后持续做红队/过度拒答/能力回归检查。
5. 对当前 TRL API、模型/数据格式和硬件兼容性做版本冻结。为用户在容器或异机运行，需交付依赖锁、配置、代码、数据/输出路径、启动命令与明确的日志/报告产物；仅仓库静态代码不算实验结果。

## 未验证边界

本轮没有加载模型、训练或测量 GPU/CPU 速度；未验证哪种 3B/4B 模型和哪个 trainer 组合适合用户实际容器。前述文档/论文用于确定候选方法和结构关系，不代表本地重现、业务方规则批准、生产安全保证或效果承诺。算法变体与 API 会随工具版本变化，开写相应章节及准备运行容器时应重新核对。
