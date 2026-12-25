# 动作预测与策略训练配置的证据边界（2026-12-25）

- [ABCD 官方说明，master](https://github.com/asappresearch/abcd/blob/master/README.md)：一手任务定义。AST、CDS 是不同任务；动作预测从 30 个坐席操作中选择，不能单凭此项推断开放回复质量或业务执行成功。
- [TRL GRPOConfig，main](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py)：一手实现接口。配置中除 dr_grpo 外还有 sapo 和 vespo 等损失选项。核验训练时要记录具体损失和归一化设置，不按 Trainer 名称认定算法。开发分支可变，不证明某个发行版已支持，也无效果比较结论。
