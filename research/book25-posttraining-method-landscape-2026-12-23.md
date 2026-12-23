# 第25册后训练方法全景查漏（2026-12-23）

## 研究问题与范围

- 完整阅读第25册简介中的后训练技术清单，检查是否覆盖当前公开资料中的主要后训练方法族，并为后续章节安排补入缺失项。
- 范围是“方法术语清单与分类”，不是对每个新方法做精确算法复现或效果结论；此处新增条目均为候选覆盖项，不能当作已实操。

## 检索记录

- 检索日期：2026-12-23。
- 关键词：large language model post-training methods survey taxonomy; TRL trainers; preference optimization variants CPO TDPO KTO ORPO SimPO; online iterative DPO self-rewarding SPIN; RLHF RLVR RLOO REINFORCE++ GRPO DAPO GSPO; LoRA variants survey; rejection sampling self-improvement STaR ReST RAFT。
- 类型：官方框架文档（Hugging Face TRL）、综述/课程、论文摘要与技术文章。技术文章仅用于发现方法名称和族系线索，具体机制与效果在纳入某章实操前再按原始论文核验。

## 主要来源与支持范围

### TRL 训练器分类（官方文档，2026-12-23 查阅）

- 来源：https://huggingface.co/docs/trl/main/index
- 支持内容：TRL 将训练器按在线方法（AsyncGRPOTrainer、GRPOTrainer、RLOOTrainer）、奖励建模（RewardTrainer）、离线方法（SFTTrainer、DPOTrainer、KTOTrainer）、蒸馏（DistillationTrainer）和实验性方法（GMPOTrainer、CPOTrainer、ORPOTrainer、BEMATrainer、GKDTrainer、GOLDTrainer、IWOPDTrainer、SDFTTrainer、SDPOTrainer）组织。
- 边界：某方法出现在框架文档只表示存在实现入口，不代表已在本项目安装、运行、兼容或有效；框架的新增训练器也不等于该方法的论文结论。
- 可用于：补入 RLOO、GMPO、AsyncGRPO、CPO、ORPO、KTO、GKD、GOLD/IW-OPD/SDFT/SDPO 等术语候选；其中 GMPO、GOLD、IW-OPD、SDFT、SDPO 等标为待核查漏。

### 后训练方法综述与前沿配方（课程/综述性资料）

- 来源：arXiv:2502.21321，LLM Post-Training: A Deep Dive into Reasoning Large Language Models（https://arxiv.org/abs/2502.21321）；配套资源库 https://github.com/mbzuai-oryx/Awesome-LLM-Post-training。
- 支持内容：后训练可由监督微调、奖励建模（显式/隐式、结果奖励/过程奖励）、策略优化（PPO、RLHF、RLAIF、DPO、ORPO、GRPO、TRPO 等）、纯强化学习配方（冷启动、拒绝采样、推理强化、蒸馏）和评估构成；TRPO 也被列为策略优化方法之一。
- Frontier Post-Training Recipe Survey（https://rlhfbook.com/teach/course/conversation-01）总结了 SFT→reward model→PPO、SFT→DPO→RLVR、Llama 2/3 的拒绝采样与迭代、DeepSeek R1 的冷启动/推理 RL/拒绝采样 SFT 与 MOPD 等配方。
- 边界：综述和课程给出的配方不是本项目的审批政策或默认路线；各模型论文的收益条件、数据和资源不能直接移植为客服项目结果。

### 偏好优化与在线/迭代方法线索

- TRL 文档列出的 DPO/KTO/ORPO/CPO 与 GKD/GMPO 等入口；公开综述/技术文章列出 IPO、SimPO、SLiC-HF、cDPO、sDPO、TDPO、SPO 等变体线索（如 https://cloud.tencent.com.cn/developer/techpedia/2717/21997、TDPO 摘要页 https://alphaxiv.org/zh/abs/2404.11999）。这些文章只支持“方法名与大致改进方向”的发现。
- Online & Iterative DPO Cheatsheet（https://ac.fzhiy.net/post-training-playbook/cheatsheet-online-iterative-dpo-en.html）区分离线 DPO 与在线/迭代 DPO，并列举 self-rewarding、self-play 等自生成偏好路线；SPIN（Self-Play Fine-Tuning）和 Self-Rewarding Language Models 作为迭代自博弈/自奖励路线线索。
- 边界：上述新增变体的精确 loss、假设、数据要求和效果需在具体章节实施前按原始论文核对；本轮不写入具体数值效果。

### 强化学习与可验证奖励线索

- 复旦大学/字节等 RL×LLM 生命周期综述页面（Reinforcement Learning Meets Large Language Models: A Survey of Advancements and Applications Across the LLM Lifecycle，https://agifrontier.github.io/tutorials/reinforcement-learning-meets-large-language-models-a-survey-of-advancements-and-/）列出 REINFORCE、TRPO、PPO、GRPO、RLVR、DAPO、REINFORCE++、RLAIF、DPO 等路线；本项目既有章节已覆盖 PPO、GRPO、DAPO、Dr.GRPO、GSPO、DHPO、DCPO、GAPO，但简介表格尚未列出 RLOO、REINFORCE++、ReMax、TRPO、GMPO、AsyncGRPO。
- TRL 在线训练器列表支持 RLOO、GRPO、AsyncGRPO 与 GMPO 作为实现入口；RLLOO 等缩写的展开和具体机制仍以对应论文为准。

### 参数高效方法、安全评估与控制类线索

- LoRA 变体综述线索（https://www.alphaxiv.org/zh/abs/2601.22708）按秩分配/共享、优化稳定性、初始化、MoE 集成等轴列出 AdaLoRA、VeRA、ReLoRA、ShareLoRA、LoRA+、rsLoRA、DoRA、PiSSA 等变体；这些作为后续 LoRA/PEFT 章的候选查漏项，不宣称本项目已经需要全部实现。
- 安全评估与控制侧已有前24册基础：PAIR、TAP、AutoDAN、GCG 等红队/越狱方法，guard 模型（如 Qwen3Guard 类安全分类器）、ROME/MEMIT 知识编辑、CAA/representation steering 等，作为简介清单补全对象；具体评估协议在后续安全章节核验。

## 对照简介后发现的缺口与处理

1. 偏好优化：补充 cDPO、CPO、TDPO、Online/Iterative DPO、SPIN、Self-Rewarding；并保留 IPO、KTO、ORPO、SimPO、SLiC-HF。
2. 在线强化学习：补充 RLOO、REINFORCE++、ReMax、TRPO、GMPO、AsyncGRPO；保留 PPO/RLHF/RLAIF、RLVR、GRPO、DAPO、Dr.GRPO、GSPO、DHPO、DCPO、GAPO 各变体；增加 ORM（结果奖励模型）与 PRM（过程奖励模型）的术语区分。
3. 合成/筛选/蒸馏：补充 Best-of-N 与 RFT（拒绝采样微调）的区分，补入 STaR、ReST/ReST-EM、RAFT 等自改进路线，以及 TRL 中 GOLD/IW-OPD/SDFT/SDPO 等实验性训练器的待核候选。
4. PEFT/合并/控制：补充 AdaLoRA、LoRA+、rsLoRA、PiSSA、VeRA 等 LoRA 变体候选；补充 ROME、MEMIT、CAA 等具体编辑/表征控制名称。
5. 安全与评估：补充 PAIR、TAP、AutoDAN、GCG、guard 模型与 judge 校准等具体评估/控制术语。
6. 边界：Best-of-N、自一致性、思维树/搜索、Self-Refine、RAG、提示模板、长期记忆属于推理时或系统侧方法，不更新模型权重，不计入后训练方法覆盖。

## 证据边界

- 以上新增条目主要是方法名录发现；除项目既有章节已有实操外，均尚未准备匹配数据、实际运行或验证效果。
- TRL 文档只证明框架提供训练器入口；综述和技术文章只支持方法分类和名称，不支持本项目的收益、资源或生产适用性结论。
