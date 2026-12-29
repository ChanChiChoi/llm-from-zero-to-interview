# 第25册后训练方法全景查漏（2026-12-23）

## 2026-12-26｜轨迹比较、模型编辑与文本向量适配

已核对以下九篇原论文的题名、编号及部分摘要，未逐项核实全文细节或复现实验。SP3O 原文针对一般偏好强化学习，不据此认定已在大模型后训练中验证。

- [P3O](https://arxiv.org/abs/2310.00212)、[SP3O](https://arxiv.org/abs/2608.02951)、[LamPO](https://arxiv.org/abs/2605.21235)：区分整条轨迹比较、局部片段比较和组内优势分解。
- [Meta-Rewarding](https://arxiv.org/abs/2407.19594) 评价评判本身；[Search-R1](https://arxiv.org/abs/2503.09516) 训练多轮搜索并屏蔽检索词元的策略损失。
- [MEND](https://arxiv.org/abs/2110.11309) 学习梯度变换；[SERAC](https://arxiv.org/abs/2206.06520) 借助显式记忆选择性应用修订。
- [LLM2Vec](https://arxiv.org/abs/2404.05961) 与 [NV-Embed 第 3.3 节](https://arxiv.org/abs/2405.17428) 训练的是向量编码能力，与利用检索证据生成答案分开。

## 2026-12-26｜广搜后训练，再按训练对象归类

以“大模型 后训练”和“large language models post-training”检索，参考[后训练综述](https://arxiv.org/abs/2503.06072)寻找遗漏；下列方法核对原论文摘要，未复现或比较效果。

- [DEITA v2](https://arxiv.org/abs/2312.15685v2) 收录选样方案而非模型名；[主动查询 RLHF v2](https://arxiv.org/abs/2402.09401v2) 区分理论 APPO 和面向语言模型微调的 ADPO，此处只列后者。
- [PAL](https://arxiv.org/abs/2406.08469)、[Personalized Soups](https://arxiv.org/abs/2310.11564)、[Spectral Souping](https://arxiv.org/abs/2605.20408) 分别学习偏好差异、独立维度策略与可在线组合的策略基。单独分组依据是保留用户间差异，而不是是否采用合并。
- [HybridFlow](https://arxiv.org/abs/2409.19256) 区分控制流程和策略权重重分片；[AReaL](https://arxiv.org/abs/2505.24298) 解决采样与训练相互等待；[PACE](https://arxiv.org/abs/2609.36830) 处理异步轨迹滞后。只列专用于生成与策略更新协作的工程方法。

## 2026-12-26｜跳出现有十五组的查漏

已核对下列九篇原论文的 arXiv 编号与题名；部分页面超时，未逐项核实摘要细节及版本，未复现。分组是编辑取舍，不主张五组与 SFT、RL 或蒸馏互斥。

- [ReFT v3](https://arxiv.org/abs/2404.03592v3)：方法族与具体实例 LoReFT 分列；收录依据是训练干预函数，非仅在推理时修改激活。
- [LongLoRA v3](https://arxiv.org/abs/2309.12307v3) 与 [LongAlign](https://arxiv.org/abs/2401.18058)：区分扩展上下文和在长输入上学习指令，未将打包本身另列为方法。
- [Coconut](https://arxiv.org/abs/2412.06769) 与 [CODI](https://arxiv.org/abs/2502.21074)：区分连续隐藏状态回送与自蒸馏，不由隐藏状态回送推断推理忠实性。
- [LCPO](https://arxiv.org/abs/2503.04697) 与 [BudgetThinker](https://arxiv.org/abs/2508.17196)：只收控制预算的训练方案，不把推理截断或成品模型名当作独立算法。
- [长文语言校准](https://arxiv.org/abs/2404.00474) 与 [CLC](https://arxiv.org/abs/2502.19110)：分别核对基于读者判断的奖励和不确定性感知改写。只收 CLC 的微调部分，不把完整框架的统计保证归给微调模型。

## 2026-12-26｜检索、工具、造数与排序反馈

以下是待逐项复核的论文线索。本轮联网未返回可读摘要或正文，未确认版本、段落和方法对应关系，未复现实验，不据此比较效果。

- 同缩写：[奖励排序 RAFT v4](https://arxiv.org/abs/2304.06767v4) 选择训练回答；[检索增强 RAFT v2](https://arxiv.org/abs/2403.10131v2) 训练从干扰材料中选证。另见 [Self-RAG v1](https://arxiv.org/abs/2310.11511v1) 的检索判断与反思标记。
- 自监督与数据生成：[Toolformer v1](https://arxiv.org/abs/2302.04761v1) 学习工具调用；[Magpie v2](https://arxiv.org/abs/2406.08464v2) 从对话模板生成指令；[指令反向生成 v3](https://arxiv.org/abs/2308.06259v3) 从已有文本反推指令。
- [SCoRe v2](https://arxiv.org/abs/2409.12917v2) 用自身多轮轨迹学习纠错；[Quark](https://arxiv.org/abs/2205.13636) 用奖励分档标记做条件训练。
- [RRHF](https://arxiv.org/abs/2304.05302)、[PRO](https://arxiv.org/abs/2306.17492)、[IRPO](https://arxiv.org/abs/2504.15477) 分别核对回答分数排序、列表逐次比较与位置相关反馈；[PanGu-Coder2 第 3 节](https://arxiv.org/pdf/2307.14936#page=3) 说明 RRTF 的采样、排序与训练流程。

## 2026-12-26｜适配方法与训练样本构造补查

- [PEFT 官方方法目录](https://huggingface.co/docs/peft/en/index)与 [TRL 官方目录](https://huggingface.co/docs/trl/en/index)：用于核对方法名称和已有实现入口，网页未锁定版本，不据此判断相对效果或本地可用性。
- [LESS](https://arxiv.org/abs/2402.04333) 与[离线人类反馈学习](https://arxiv.org/abs/2308.12050)：分别待核对梯度选样和反馈学习方法。本轮联网未取得可读正文，上述目录与论文均作检索线索，不作为完成核验或复现的证据。
- 从失败轨迹分叉到长短答案配对的八项是对数据工程做法的描述性命名，不作为八篇独立算法论文或已验证收益记录。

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

## 2026-12-26 · 术语表扩查：反馈、网页操作、压缩与草稿训练

以下为原论文摘要级核对，链接指向 arXiv 版本记录。仅用于辨别训练机制，未复现或比较收益。

- E：[Safe RLHF](https://arxiv.org/abs/2310.12773) 区分奖励与成本，[Deliberative Alignment](https://arxiv.org/abs/2412.16339) 训练规范推理；[BCO](https://arxiv.org/abs/2404.04656) 用单条反馈，[SPPO](https://arxiv.org/abs/2405.00675) 用自博弈胜率，[S-SPPO](https://arxiv.org/abs/2606.01561) 校准语义近似的胜负对。
- J：[WebRL](https://arxiv.org/abs/2411.02337) 从失败尝试构造在线课程，不只是回放原轨迹。
- X：[Gisting](https://arxiv.org/abs/2304.08467)、[AutoCompressors](https://arxiv.org/abs/2305.14788)、[ICAE](https://arxiv.org/abs/2307.06945) 学习压缩输入表示，区别于 Q 组直接扩展可读窗口。
- Y：[Medusa](https://arxiv.org/abs/2401.10774) 两种方案按主干是否更新区分；[EAGLE](https://arxiv.org/abs/2401.15077) 与 [EAGLE-3](https://arxiv.org/abs/2503.01840) 按预测特征还是词元区分。只收训练环节，不将推理时的候选验证另列为后训练。

## 2026-12-26 · 术语表扩查：指令样本、知识边界与文档重排

据原论文摘要和方法说明核对训练对象与监督信号，未复现实验。模型名用于标识对应训练方案，不另列模型产品。

- A、B：[AlpaGasus](https://arxiv.org/abs/2307.08701) 用外部模型筛选，[IFD](https://arxiv.org/abs/2308.12032) 看模型自身的指令跟随难度；[COIN](https://arxiv.org/abs/2402.11138) 对比指令表示，[Response Tuning](https://arxiv.org/abs/2410.02465) 移除指令输入。
- M：[AlphaEdit](https://arxiv.org/abs/2410.02355) 约束参数修改方向，[WISE](https://arxiv.org/abs/2405.14768) 隔离新旧知识并学习路由。
- T：[R-Tuning](https://arxiv.org/abs/2311.09677) 构造拒答示范，[RLKF](https://arxiv.org/abs/2403.18349) 学习知识边界奖励，[SaySelf](https://arxiv.org/abs/2405.20974) 训练解释和置信度。这里关注知识不足，不是安全策略禁止回答。
- I、Z：[RankRAG](https://arxiv.org/abs/2407.02485) 联合训练排序与作答，归 I。专门训练重排器的 [FIRST](https://arxiv.org/abs/2406.15657)、[Rank1](https://arxiv.org/abs/2502.18418)、[ReasonRank](https://arxiv.org/abs/2508.07050) 归 Z，分别学习编号分数、逐篇推理和列表推理，不同于 W 的独立向量编码。

## 2026-12-26 · 术语表扩查：过程反馈、持续适配与跨语言迁移

按原论文的方法说明区分训练信号和参数更新方式。仅核对方法，不据此推断项目收益；未复现实验。

- E：[Math-Shepherd](https://arxiv.org/abs/2312.08935) 和 [OmegaPRM](https://arxiv.org/abs/2406.06592) 构造步骤标签；[PAV](https://arxiv.org/abs/2410.08146) 预测成功概率的变化；[Implicit PRM](https://arxiv.org/abs/2412.01981) 从结果监督分解出过程奖励，[PRIME](https://arxiv.org/abs/2502.01456) 进一步在线更新奖励模型与策略。
- K、L：[mDPO](https://arxiv.org/abs/2406.11839) 加入图像条件比较；[DELLA-Merging](https://arxiv.org/abs/2406.11617) 按增量幅度分配丢弃概率，区别于 DARE。
- O：[O-LoRA](https://arxiv.org/abs/2310.14152) 隔离任务子空间；[SOAR](https://arxiv.org/abs/2610.16664) 对齐后逐方向合并。两者主要解决连续学习的干扰。
- AA：[少量多语示范混合](https://arxiv.org/abs/2401.01854) 和 [Bactrian-X 适配器方案](https://arxiv.org/abs/2305.15011) 分别共享或拆分语言适配参数；[隐式跨语言奖励](https://arxiv.org/abs/2503.04647) 迁移标注信号，[CRPO](https://arxiv.org/abs/2608.23149) 联合排序。描述性名称不是新增论文缩写，数据集不独立计项。

## 2026-12-26 · 术语表扩查：代码执行反馈、记忆策略与偏好学习

以下按原论文核对训练信号，未复现实验。只收训练策略，不把运行测试、存储记忆或搜索本身当作后训练。

- E、G：[DPOP](https://arxiv.org/abs/2402.13228) 约束优选回答概率；[树搜索迭代偏好学习](https://arxiv.org/abs/2405.00451) 将步骤数据采集与策略更新组成循环。
- AB：[CodeRL](https://arxiv.org/abs/2207.01780) 训练评判模型，[PPOCoder](https://arxiv.org/abs/2301.13816) 结合执行与结构反馈，[RLTF](https://arxiv.org/abs/2307.04349) 利用错误位置，[StepCoder](https://arxiv.org/abs/2402.01391) 结合补全课程与执行覆盖。已有 RRTF 侧重候选排序，仍归 E。
- AC：[长文 MemAgent](https://arxiv.org/abs/2507.02259) 学习覆盖式更新，[Memory-R1](https://arxiv.org/abs/2508.19828) 分训管理与回答策略，[Mem-α](https://arxiv.org/abs/2509.25911) 训练分层写入，[多记忆源 MemAgent](https://arxiv.org/abs/2609.32521) 学习路由。两篇 MemAgent 是同名的不同工作。

## 2026-12-26 · 术语表扩查：蒸馏目标与多模型协作

按原论文摘要核对训练机制，RouteLLM 另查正文第 4.2、5 节。未复现实验。

- H：[DistiLLM](https://arxiv.org/abs/2402.03898) 结合偏斜 KL 与样本复用，[TAID](https://arxiv.org/abs/2501.16937) 调节中间目标。[SKD](https://arxiv.org/abs/2410.11325) 修改生成文本，[SpecKD](https://arxiv.org/abs/2510.24021) 筛选损失位置，两者都不以训练解码草稿头为目的。
- AD：[RouteLLM](https://arxiv.org/abs/2406.18665) 只收微调生成式分类器的方案；[Co-LLM](https://arxiv.org/abs/2403.03870) 学习逐词元分工；[CALM](https://arxiv.org/abs/2401.02412) 学习跨模型读取表示。三者保留多个模型参与推理，不是合并权重。
