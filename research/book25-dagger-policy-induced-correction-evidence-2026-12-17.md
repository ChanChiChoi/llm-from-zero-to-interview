# DAgger / Dataset Aggregation 与第25册项目适配证据（2026-12-17）

## 研究问题与范围

核对第5册第17章列出的 DAgger（Dataset Aggregation）是否应进入第25册后训练实操清单，并确定它与当前客服流程建议助手的对应边界。材料限于 DAgger 原始论文、一个近期闭环后训练应用的作者预印本，以及本项目现行服务/反馈合同；不把自动驾驶论文结果外推为客服效果。

## 来源与证据

### 原始方法

- Stéphane Ross、Geoffrey Gordon、J. Andrew Bagnell，*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*，AISTATS 2011，PMLR 15:627–635。原文指出，顺序任务中先前预测会改变后续状态；仅在专家访问状态上训练的监督模仿可能遭遇分布变化与错误累积。DAgger 迭代运行当前学习策略，在其诱导的状态上查询专家标签，把新样本并入历史数据，再以在线学习方式更新策略。论文的保证依赖其在线学习与任务假设，不能直接移植到任意语言模型或本项目服务。[PMLR 论文页](https://proceedings.mlr.press/v15/ross11a.html)；[论文 PDF](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

### 近期闭环后训练实例

- Liangyu Zhong 等，*RoG-DAgger: Rollout-Guided Post-Training for End-to-End Driving*，arXiv v2，2026-12-03。论文明确将 DAgger 用于闭环策略后训练：在策略实际诱导的状态收集专家示范；并讨论专家候选动作空间、接管时机，以及教师观察是否超出学生可见信息等数据质量问题。这是驾驶任务的作者预印本，不证明文本客服模型收益，也不是本项目兼容性/性能证据。[arXiv v2](https://arxiv.org/abs/2608.24525)

### 本地 rollout 的 API 依据

- Hugging Face Transformers 文档说明 `apply_chat_template` 接受含 `role`/`content` 的消息列表，`add_generation_prompt=True` 用于标记 assistant 回复起点；当前文档给出 `return_tensors="pt"` 的模型输入示例。DAgger runner 用该入口重放与训练时一致的 response-SFT chat template，并以 greedy `generate` 产生动作候选。[Chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- Transformers generation 文档将 `max_new_tokens` 定义为生成长度上限，runner 对每步使用固定上限并关闭 sampling/beam search；这使同一 revision、提示和解码设置下的 rollout 便于复核，但不消除模型/硬件版本差异。[Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)
- PEFT 文档提供 `PeftModel.from_pretrained(base_model, adapter_path)` 的 adapter 加载入口。项目 runner 还要求 response SFT 产物具有 `model_lineage.json`，并核对 base model 与 revision；API 本身不会替我们证明 adapter 与训练数据的业务适用性。[PEFT model reference](https://huggingface.co/docs/peft/en/package_reference/peft_model)

以上是对当前官方文档接口的核对，不是已在本项目锁定版本或目标 GPU 上运行验证的证据。项目的 `requirements-sft.txt` / `requirements-peft.txt` 锁定配置仍需在目标容器检查兼容性。

## 对第25册的判断

DAgger 是一种迭代专家示范收集与数据聚合流程，不是独立的语言模型 loss，也不自动等于 PPO、RLHF 或 on-policy 蒸馏。它与普通 SFT 的差异在数据状态分布：新标签来自当前策略实际到达的状态，并与此前数据聚合；权重更新仍可通过监督学习完成。

本项目的第28章服务只生成供人工复核的内部草稿，不执行建议动作；目前也没有反馈写入端点或已审核的可执行状态转移。因此仅让 reviewer 修改一条已生成回答，属于 model-in-the-loop 的监督纠错/样本聚合，不能声称是严格 DAgger，也不能引用 DAgger 的在线学习保证。若要实践闭环 DAgger，必须另外建立明确标为合成/沙盒的客服流程环境，给出版本化初始状态、可见观察、有限动作、确定的模拟转移与可追溯专家标签；未经审核的业务动作边和真实支付/订单副作用均不得进入模拟器。

项目候选流程：从经批准的训练起始样本开始，固定学生 revision 与模拟器合同；在沙盒中运行学生策略，让所选动作改变下一观察；记录模型诱导状态和失败；由受权审核者或可审计的合成规则提供纠正标签；将纠正样本并入上一轮训练集，再做独立于 holdout 的监督更新。比较时至少记录每轮 expert correction/intervention 比例、任务完成率、无效/危险动作、错误族覆盖、人工标注量与推理/训练成本。只在同一轮重复训练最近错误而丢弃旧轮数据，不能称作历史聚合。

## 未解决边界

- 第25册当前是否需要独立模拟器，须由项目问题和已审核流程合同决定；本次已静态交付合成闭环支线，但没有审批、rollout、人工标签、模型更新或评估结果。
- 如果没有动作影响后续观察的可信闭环环境，保留 DAgger 的术语与适用条件说明，并将实际项目流程标作“DAgger-inspired correction aggregation”；不以单轮回答 SFT 代替 DAgger 实操完成。
- 用户容器尚无 DAgger 数据生成、沙盒运行、模型更新或效果评估结果。

## 2026-12-17：策略状态走查与纠正包边界

- 复核 PMLR 原论文 §3.1：每轮在当前策略诱导的状态分布上采样，将访问状态与专家动作配对，加入历史数据后训练下一轮策略；专家/学生混合执行是可选采集方式。该机制支持本章逐状态追踪，但不支持把项目的合成规则称为领域专家经验。[原论文 §3.1](https://proceedings.mlr.press/v15/ross11a.html)
- 复核 `imitation` 官方实现文档：低层 `DAggerTrainer` 支持分轮交互式采集和历史 demonstrations 持续训练；trajectory collector 可按 beta 在专家/学生动作间切换，同时记录专家动作。[DAgger API 文档](https://imitation.readthedocs.io/en/latest/algorithms/dagger.html)。这是软件实现参考，不是本项目兼容性或效果证据。
- 第29章新增的完整状态轨迹是人工构造的教学示意，不是模型预测、实际 rollout 或本地效果数据。代码、合同或状态转移修改后，需重新生成外置审批模板并由用户重新审核，因为 sidecar 绑定 runner hash。
- 待实操项仍是用户审核合同/场景/runner、目标容器 rollout、逐条人工审核、D1 训练和固定 dev 对照；官方资料不替代这些结果。
