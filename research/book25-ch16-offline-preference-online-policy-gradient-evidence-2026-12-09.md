# 第25册：离线偏好优化与在线策略更新的结构证据（2026-12-09）

## 研究问题

旧版第十六章把 IPO、KTO、ORPO、SimPO、RLOO 和 REINFORCE++ 组织在同一“偏好学习”章内。本轮核对固定版本的 trainer 数据合同、算法论文与当前工具 API，判断这些方法是否消费相同监督信号，以及章纲是否应按项目训练循环调整。研究用于工程内容组织，不宣称哪种算法在本项目效果更好。

## 核对到的事实

- TRL v1.19.0 区分 preference（prompt/chosen/rejected）、unpaired preference（prompt/completion/label）和 prompt-only；它将 DPO、KTO、RLOO、experimental ORPO 分别映射到不同或部分不同的训练数据类型。[TRL 数据格式文档](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)
- KTO 使用每条 completion 的 desirable/undesirable 二元监督。TRL 可将 pairwise preference 拆成两条单样本，但官方文档明确要求先确认每个 chosen 绝对可取、每个 rejected 绝对不可取，因为一组相对选择中的两条 completion 可能都好或都差。[TRL KTO 文档](https://huggingface.co/docs/trl/v1.19.0/kto_trainer) [数据转换说明](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)
- TRL v1.19.0 DPOTrainer 的 IPO 实现对 completion log-prob 按有效 token 求平均，并将 chosen/rejected 平均分差对齐到 1/(2 beta) 后使用平方误差；这是该固定实现的行为，正文要与代码版本绑定。[固定版本源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)
- SimPO 论文定义平均序列 log-prob 的 reference-free 隐式奖励，并加入 target reward margin。TRL v1.19.0 的 `sigmoid_norm` 则对 policy-reference log-ratio 分数按 completion 长度归一化后计算 sigmoid loss；它仍依赖 reference，且没有 SimPO margin 参数。因此不能把 loss 名称或“长度归一化”单独当作完整 SimPO 实现。[SimPO 原论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) [TRL 固定源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)
- ORPO 论文提出把 odds-ratio preference 项与 SFT 目标放入同一偏好优化过程；TRL v1.19.0 的接口位于 experimental.orpo 路径，依赖版本升级时须重新核对导入和参数。[ORPO 论文](https://aclanthology.org/2024.emnlp-main.626/) [TRL experimental ORPO 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- RLOO 采用在线 rollout 与 REINFORCE-style 更新；其按同一 prompt 的其他样本构造 leave-one-out baseline。TRL v1.19.0 数据类型表把 RLOOTrainer 的输入列为 prompt-only。[RLOO 论文](https://aclanthology.org/2024.acl-long.662/) [TRL RLOO 文档](https://huggingface.co/docs/trl/v1.19.0/rloo_trainer) [数据类型表](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)
- REINFORCE++ 论文定义全局 batch advantage normalization，并区分 REINFORCE++ 与 REINFORCE++/w baseline（组采样）两个版本。OpenRLHF 0.10.2 当前文档将 PPO、RLOO、REINFORCE++ 与 REINFORCE++-baseline 列为 estimator 选项；官方示例的 Ray/vLLM/多卡资源形态不能证明适合本项目的单卡目标容器。[REINFORCE++ 原论文 v9](https://arxiv.org/abs/2501.03262) [OpenRLHF 0.10.2 指南](https://openrlhf.readthedocs.io/en/latest/agent_training.html)

## 章纲调整决定

1. 第十四章工作标题改为“用奖励驱动在线策略更新：PPO、RLOO 与 REINFORCE++”。共同特征是 prompt-only 在线 rollout 与标量奖励，但每种方法保持独立数据合同和训练实现；增加 REINFORCE++-baseline 覆盖项。
2. 第十六章工作标题改为“实践离线偏好优化变体：IPO、KTO、ORPO 与 SimPO”。增加 pairwise 与 absolute binary label 的准入差别、KTO 绝对标签检查、ORPO experimental API 版本核对，以及 SimPO margin 的实现准入。
3. 这只是按实际训练信号做出的当前组织方案，不冻结章节数量或归属。未来样本审查、单卡兼容、训练错误和评估结果可继续触发拆章、并章、改题或重排。
4. 术语覆盖台账仍以每种方法单独真实实操为关闭标准；统一章节归类不能替代数据、代码、真实运行、评估、问题分析和改进尝试。

## 未验证边界

没有安装训练依赖、下载模型、运行 trainer、生成 rollout 或训练任何分支。TRL v1.19.0 和 OpenRLHF 0.10.2 的接口尚未在目标容器验证；RLOO/REINFORCE++ 的小模型资源成本、LoRA 支持、生成吞吐和训练稳定性仍未测。论文中报告的 benchmark 结果不代表客服任务效果。下一轮实现前应重新核对使用的精确版本，再以项目获批数据和目标机器进行小规模运行。

## KTO 数据合同与 TRL v1.19.0 批次实现补充

### 方法信号与 pairwise 转换边界

- TRL v1.19.0 的 KTOTrainer 接受 standard 或 conversational unpaired preference：每条记录含 prompt、completion 与 boolean label；也允许传入 pairwise preference 并自动令 chosen=True、rejected=False。[KTO 数据格式](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#expected-dataset-type-and-format)
- KTO 论文第 4.1 节明确说，他们把偏好 winner/loser 分别假设为 desirable/undesirable 只是为简化实验采用的朴素假设，更复杂的 preference 到 binary feedback 分解可能更好；论文另做 one-y-per-x 实验以剥离成对偏好痕迹。[KTO 原论文：数据说明](https://arxiv.org/html/2402.01306#S4.SS1.SSS2)
- 项目决定是不把 pairwise chosen/rejected 自动改写成绝对标签，而是给单条回答做 blind absolute review，保留 uncertain、low-confidence 和 disagreement。此决定对应 KTO 的监督语义与当前项目需要，不表示论文禁止转换。

### 固定实现的 loss、log-prob 与 KL 估计

- TRL v1.19.0 固定版 KTO 文档将单样本输入解释为 desirable/undesirable boolean，并给出基于策略/reference log-ratio、batch estimated KL、beta 与分类权重的价值函数和 KTO loss。[TRL KTO loss 说明](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#computing-the-loss)
- 核对固定版 [`KTOTrainer._compute_loss`](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/kto_trainer.py)：completion token log-prob 通过 completion mask 后按序列求和；IPO 的 TRL v1.19 DPOTrainer 实现则按有效 token 数平均。KTO 会对 batch collator 生成的错配 completion 计算 policy/reference log-ratio，取 batch mean、detach，并将 KL 估计下限 clamp 为 0。正文应描述为该版本的 batch estimate，不能称为逐 prompt 的精确 KL。
- 官方文档规定估计 KL 的 loss（KTO 默认）per-device train batch 必须大于 1，并使用 sequential sampling 保持错配关系稳定；建议 per-step train batch 至少 4、effective batch 16–128，且梯度累积不会增加单步 KL 估计样本。文档还建议根据 desirable/undesirable 比例设置两侧 loss weights，使加权正负样本数比在 1:1 到 4:3 之间。[TRL v1.19.0 batch 建议](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#batch-size-recommendations) [类别权重建议](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#imbalanced-data)
- 文档将 beta=0.1 下 $10^{-6}$ 描述为多数模型通常不应超过的学习率，并给出一般范围提示。项目脚本采用 $10^{-6}$ 作为保守起跑配置；它不是已验证的客服模型最优值。KTO 原论文中的超参数设置与 TRL 文档版本建议不可混作同一条规则。[TRL v1.19.0 学习率建议](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#learning-rate-recommendations) [KTO 原论文超参数部分](https://arxiv.org/html/2402.01306#S4.SS2)

### PEFT reference 与项目数据准入

- 固定 TRL v1.19.0 源码：传入 `peft_config` 时，KTOTrainer 会在传入的基础模型上创建新 adapter；如果本身传入 PeftModel，则会在 PEFT 0.20+ 复制现有 default adapter 作为 ref adapter。项目 `train_kto.py --method lora` 走前者：从完整 assistant-response SFT 模型加载，再由 Trainer 加新 LoRA policy adapter，关闭该 adapter 时回到同一个 SFT reference。`--method full` 则显式加载独立 SFT reference 副本，显存要求更大。[TRL KTOTrainer PEFT 初始化源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/kto_trainer.py)

### 证据等级与未验证边界

KTO 目标和偏好转换局限来自原论文；数据格式、超参数和 batch 约束来自固定 TRL v1.19.0 官方文档；completion log-prob 聚合及 reference adapter 路径来自固定 tag 的 trainer 源码。它们能支撑方法解释和项目实现选择，不能证明项目生成的数据达到标注质量、该损失改善客服行为、当前 GPU 显存足够或依赖在目标容器兼容。未执行 review/export/preflight/training，未下载模型或安装依赖。

## ORPO v1.19.0 实现与客服项目入口（2026-12-09）

### 问题与来源范围

核对 ORPO 原论文、ACL Anthology 正式论文记录，以及 TRL v1.19.0 固定 tag 的 `experimental/orpo/orpo_trainer.py`，回答三件事：ORPO 的合并目标如何与客服偏好数据连接；本项目应从通用 Instruct 还是 response-SFT 起步；固定 Trainer 的 mask、截断与 LoRA API 对 runner 造成哪些限制。检索平台为网页搜索与官方原始码，检索日期 2026-12-09；固定版本 API 的本地容器行为仍待目标环境验证。

### 论文主张与固定 Trainer 的具体实现

- ORPO 论文将其称为单阶段、reference-model-free 的 monolithic preference optimization，摘要指出 SFT 对成功收敛仍重要；论文实验报告只支持其具体模型/数据/评测条件，不推导本客服项目收益。[ACL Anthology 论文记录与摘要](https://aclanthology.org/2024.emnlp-main.626/)
- 固定 TRL v1.19.0 的 Trainer 导入路径是 `trl.experimental.orpo.ORPOTrainer` 与 `ORPOConfig`。构造器接收 model、args、pairwise train/eval dataset、processing_class 和可选 peft_config；内部先抽取 prompt、套 chat template、tokenize chosen/rejected。[固定 Trainer 原始码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- `get_batch_logps(..., average_log_prob=True)` 对有效 label token 的 log-prob 求平均，prompt label 以 `-100` mask；`odds_ratio_loss` 将该平均值转成 geometric-mean token probability，再计算 `beta * log_sigmoid(log_odds_chosen - log_odds_rejected)`。最后 `get_batch_loss_metrics` 返回 `policy_nll_loss - losses.mean()`，因此 β 在此固定实现是 odds-ratio 项的系数。[log-prob 与 OR loss 实现](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- 同一源码中的 decoder-only `chosen_nll_loss` 用格式化后 chosen prompt+completion 全序列 label，只有 padding token 设为 `-100`；prompt 本身会进入这一项。completion-only 的 mask 用于 odds-ratio log-prob，不用于这个 NLL。这是固定 Trainer 的实现细节；不能把论文中的目标式简写直接当成已核对的程序 mask。[chosen NLL mask 和总损失](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- decoder-only tokenization 对 prompt 与答案边界的一个末 token merge 做了特殊处理；超过 `max_length` 时实现会截答案 token，prompt 占满长度令 completion supervision 为空时则过滤该 row。项目 preflight 因而先拒绝超长样本和超出所支持的边界差异，以免 Trainer 静默截改经审核回答。[token boundary/truncation/filter 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- 固定实现先经 `maybe_apply_chat_template` 将会话样本转换为字符串，再由 `tokenize_row` 对显式 prompt 与 prompt+completion 使用 `add_special_tokens=False`；候选 prompt prefix 可因末 token merge 相差一个 token，并分别补 BOS/EOS。项目 preflight 已据此改成相同模板与编码路径，并对 chosen/rejected 的实际 prefix 长度分别计算总长；它对固定 Trainer 的逐样本等价仍待目标容器确认。[对话模板处理源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/data_utils.py) [ORPO tokenization 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)
- 对 PEFT，固定初始化逻辑会在传入 `peft_config` 时包装普通基座模型；若传入的已是 `PeftModel` 又同时传 `peft_config`，Trainer 明确拒绝。因此项目从通用 Instruct LoRA 起步时交给 trainer 一个新 LoRA config；从既有 SFT LoRA 起步时把原 adapter 以 trainable mode 加载后直接交给 Trainer，不再叠传新 config。[PEFT 初始化分支](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)

### 对项目实验路径的含义

- `--start-from general` 使用固定 Qwen2.5-0.5B-Instruct revision 直接做 ORPO，是本项目最接近 ORPO 单阶段目标的分支；此模型是通用 Instruct checkpoint，不是原始预训练模型。
- `--start-from sft` 使用 assistant-response SFT checkpoint/adapter，可在固定起点与已审 pairwise split 上对比 DPO/IPO；这是偏好阶段的受控比较，不能和 general-start ORPO 结果合并为单一方法效果。
- ORPO 的输入仍要求 chosen/rejected pairwise preference；KTO absolute label 不可替代。Chapter 13 的 manifest/hash/family/split 与 prompt/candidate 人工 approval 作共用数据 gate，pending synthetic candidates 不作训练。

### 证据边界

上述 mask、tokenization、PEFT 分支与总 loss 来自固定 v1.19.0 源码，不代表其他版本，也未在目标容器运行。进一步检索后，已能访问 [TRL v1.19.0 ORPO 官方文档](https://huggingface.co/docs/trl/v1.19.0/en/orpo_trainer)：它确认 `ORPOConfig` 有 `max_length`、`beta`，beta 为 odds-ratio 项权重；说明 conversational preference data 会自动套用 chat template，并列出 trainer 的 loss/奖励诊断指标。此前无法打开的是不带 `/en` 的路径，并非固定版文档缺失。本轮没有安装依赖、下载/载入模型、生成数据或启动预检/训练；更新后的 preflight 与 Trainer 逐样本 tokenization 一致性、LoRA 保存及 generation evaluator 载入仍未验证。

## SimPO 目标与固定 TRL loss 对照（2026-12-09）

- SimPO 原论文将当前策略的平均回答 token log-prob 作为 implicit reward，以长度归一化贴近逐 token 生成概率；pairwise sigmoid 目标加入 target reward margin，并且不需要 reference model。[NeurIPS 2024 原论文记录与摘要](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) [论文正文](https://proceedings.neurips.cc/paper_files/paper/2024/file/e099c1c9699814af0be873a175361713-Paper-Conference.pdf)
- 作者维护的 [SimPO README](https://github.com/princeton-nlp/SimPO) 说明作者实现曾从 `gamma` 改为 `gamma_beta_ratio`，定义为 gamma/beta；建议围绕 learning rate、beta、margin ratio 调参，且 released model 参数取决于特定基座与数据设置。项目默认 β=2.5、γ/β=0.5、lr=5e-7 仅为小模型初始配置，不复制为论文最优值或本项目结论。
- 固定 TRL v1.19.0 DPOTrainer `sigmoid_norm` 先将 policy log-prob 减去 reference log-prob 得到 chosen/rejected log-ratio 分数，再除以 completion 有效 token 数并使用 `-logsigmoid(beta * delta)`；它仍使用 reference，也未减去 SimPO margin。SimPO 的目标分数则是当前策略平均 completion token log-prob，带 target margin 且 reference-free，因此二者不能因共同使用长度归一化而等同。[固定 DPOTrainer 的 reference log-ratio 与 sigmoid_norm 分支](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)
- 项目 `train_simpo.py` 为 canonical sigmoid SimPO 写最小 `transformers.Trainer` 子类，并用固定 TRL `selective_log_softmax` 取目标 token 的 log-prob；不调用 DPOTrainer/reference model。输入 gate 仍是 approved pairwise manifest 与 `assistant_behavioral_response` SFT full/adapter。源码、依赖和盲评命令目前只是静态交付，未验证 Trainer API、adapter 保存、GPU 占用或客服效果；作者仓库 7B/9B 结果不能推导项目收益。

## ORPO 与 SimPO 的 pairwise 格式和反馈来源（2026-12-15）

- 固定版 [TRL v1.19.0 ORPO 文档](https://huggingface.co/docs/trl/v1.19.0/en/orpo_trainer)说明 ORPO trainer 接收标准或对话式 preference dataset，显式 prompt 是推荐格式；[固定版数据格式表](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)把 ORPO 列为 pairwise preference 输入。
- ORPO 原论文介绍 chosen/rejected 反馈对上的联合目标；SimPO 原论文同样基于成对偏好，并定义平均序列 log-prob implicit reward 与 target margin。[ORPO 原论文](https://aclanthology.org/2024.emnlp-main.626/) [SimPO 原论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html)
- **项目适配推论：** 上述 trainer 接口和方法目标规定 pairwise 样本结构，没有代替项目数据 pipeline 对反馈来源、judge calibration 或人工审批的核验。因此项目可把 `human_preference` 和 `ai_preference` 作为独立数据分支，但 AI 标签须由上游独立校准并逐条人工批准，且不能由方法名推断其与人类偏好质量等同。该选择是本项目数据合同，不是论文对 AI 标签质量的结论。

## 2026-12-16：区分偏好目标诊断与客服行为评估

- TRL v1.19.0 的 [DPOTrainer 指标文档](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer#logged-metrics)列出 loss、chosen token accuracy、chosen/rejected log-prob 与隐式 reward、reward margin 和 pairwise reward accuracy。这些指标的定义围绕 chosen/rejected 训练对及偏好目标，适合诊断目标拟合；它们本身不提供客服事实正确性、权限合规或帮助性的独立测量。这一边界是按指标定义作出的工程推论。
- HELM 原论文提出按任务场景配置多种评估指标，并以 accuracy、calibration、robustness、fairness、bias、toxicity 与 efficiency 展示跨维度取舍。[HELM 原论文](https://arxiv.org/abs/2211.09110)提供评估设计范例，但不是本项目 rubric 的效度证明，也不意味着须照搬其 benchmark。
- OpenAI 的[评估设计指南](https://developers.openai.com/api/docs/guides/evaluation-best-practices)建议围绕真实任务分布构造评估，将数值指标与人工判断结合，并介绍随机盲化的人评比较方式。它支持本章以同一客服 dev prompts、相同解码合同和盲化 rubric 独立比较 IPO/DPO；不能据此声称本项目尚待执行的人工评估已经有效或有结果。
- 本次核对只支持把“训练入口”与“行为评估”组织成两个清楚的小节；方法优劣、样本覆盖充分性和用户容器可运行性仍须由后续实操证据判断。
