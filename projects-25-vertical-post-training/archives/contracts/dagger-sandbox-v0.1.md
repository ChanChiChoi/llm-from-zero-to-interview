# 合成客服流程 DAgger 沙盒合同 v0.1

- **状态：** 合成个人学习草案，待人工审核；默认不可用于训练。
- **任务：** 让策略根据可见的合成对话和订单状态，选择一个有限流程动作；沙盒执行该动作并返回新的模拟状态。
- **数据来源：** `dagger/support-workflow-sandbox-v0.1.json`。所有订单号、客户话语、验证结果、承运状态与转移均为虚构，不来自 ABCD 真实样本或企业数据。
- **现实边界：** 沙盒不连接网络、客服系统、订单系统、支付、退款或任何业务工具；`simulate_submit_address_change` 只修改进程内对象并写入 `simulated_success` 终态。
- **任务合同：** 先取得合成订单号；再完成模拟身份核验；然后读取模拟承运状态。只有身份核验通过且承运状态为 `not_received` 才能在沙盒里模拟提交地址变更；核验失败或承运已接收时转人工。所有规则必须以该合同版本为准。
- **隐藏量：** `verification_outcome`、`carrier_status_hidden` 只由模拟环境读取。模型输入仅包含当前可见状态；`check_carrier_status` 成功后，模拟器才将承运状态写入可见状态。
- **专家标签：** `expert_action` 由合同绑定的确定性规则生成，用作可审计合成专家。审核者须先审核合同和场景文件，并确认允许个人学习用途；逐条策略访问状态仍需在 rollout review packet 中独立确认。若人工判断与 oracle 不同，停止导出并修订合同，不静默覆盖。
- **动作集合：** `request_order_id`、`request_identity_verification`、`check_carrier_status`、`simulate_submit_address_change`、`route_to_human`。其它文本、JSON 解析失败、越权/跳步动作都被沙盒拒绝并生成新的可见错误状态。
- **数据划分：** contract 中 train/dev/holdout 的 `challenge_family_id` 互斥。模型诱导 rollout 只允许从 train family 生成可训练纠正；dev 用于迭代比较；holdout 只在候选冻结后做最终 rollout。
- **实操范围：** 基线 $D_0$ 由每个场景的初始专家状态构成；DAgger 轮次 $D_{k+1}$ 是上一轮数据加上当前学生策略访问的新状态和审核纠正样本。训练仍使用现有响应型 SFT/LoRA runner，不把 DAgger 说成新 loss。
- **审核文件隔离：** rollout manifest、模型/adapter 身份与逐步 trace 属于操作者私有目录；只把 `reviewer/` 子目录里的 `correction-review-packet.jsonl` 和 `correction-review-template.jsonl` 交给审核者。packet schema v0.2 不含当前学生预测、直接模型标识、`rollout_id`、输入 manifest hash 或 oracle 标签。聚合器通过私有 manifest 中的整包哈希和 reviewer 文件中的逐项哈希恢复审计血缘；前序动作仍在策略可见状态中，可能暴露行为模式，因此不承诺绝对匿名。任何 v0.1 reviewer packet 不可直接与 v0.2 rollout 聚合。
- **已知简化：** 每个状态只给出一个 canonical expert action；不表示现实客服流程只有一种合法建议。策略模型的 exact match、模拟成功率和转人工率只描述此沙盒、固定场景和模型版本，不推断企业效果。

先用脚本生成外置审核模板，审核合同、场景和沙盒 runner；确认所有状态和动作都是虚构且不触发真实副作用，并显式批准个人训练用途。审核文件同时绑定合同、场景文件与 runner 代码哈希；任一项修改后必须重新审核。不得在仓库中填写个人信息、真实对话或真实业务政策。

运行顺序为：批准合同与场景 → 创建 $D_0$ → 在 train/dev 上运行当前策略 → 盲审 train rollout 的新状态 → 核对专家标签 → 聚合为 $D_1$ → 用现有响应型 SFT/LoRA runner 训练 → 在固定 dev 比较；候选冻结后才可显式打开 holdout。学生预测留在 rollout trace，不放进专家审核包。沙盒脚本不连接网络或业务工具；状态转移只改进程内合成状态。
