# 动作预测与策略训练配置的证据边界（2026-12-25）

2026-12-26 核对 [ABCD 官方 README 的 Scenario 和 Conversation](https://github.com/asappresearch/abcd#scenario)：`flow/subflow` 用于生成场景提示，坐席需要推断意图。不能将其描述成对话结束后才补标。候选排序是数据集的评测任务，不能据此说采集时真人从 100 条中挑选回复。

2026-12-25，英文定向核对 ACL Anthology 与 arXiv 原论文摘要；检索词 ABCD action prediction、tau-bench retail、Tulu 3 post-training。问题：初学者如何区分训练任务、可复现配方与最终用户结果。以下为论文一手陈述，未复现实验。

- Chen 等，[ABCD，NAACL 2021](https://aclanthology.org/2021.naacl-main.239/)：流程约束下的任务型对话，不提供任意企业的生产授权或退款政策。
- Yao 等，[τ-bench，2024](https://arxiv.org/abs/2406.12045)：用交互结束时数据库状态与目标状态比较，并考察重复试验可靠性。没有业务工具时不能声称完成数据库动作；回复质量另需判据。
- Lambert 等，[Tülu 3，2024](https://arxiv.org/abs/2411.15124)：公开后训练模型、数据、代码与配方可共同用于追溯实验条件；不能外推到特定客服数据上的最优方法或顺序。

- [ABCD 官方说明，master](https://github.com/asappresearch/abcd/blob/master/README.md)：一手任务定义。AST、CDS 是不同任务；动作预测从 30 个坐席操作中选择，不能单凭此项推断开放回复质量或业务执行成功。
- [TRL GRPOConfig，main](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py)：一手实现接口。配置中除 dr_grpo 外还有 sapo 和 vespo 等损失选项。核验训练时要记录具体损失和归一化设置，不按 Trainer 名称认定算法。开发分支可变，不证明某个发行版已支持，也无效果比较结论。
