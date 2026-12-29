# 第九章：用 SFT 教会模型按客服任务工作

本章先用 ABCD 的 raw-action event 复现任务跑通有大样本基线，再因后续偏好/RM/PPO 使用自然语言 assistant response 而补出独立响应型 SFT 支线。两个 target mode 各自准备标签、训练和评估，不共享分数。响应支线当前只有合成待审样本和代码入口；是否拆成单独章节，要等审核与目标容器运行结果再决定。SFT 是本册必须实际完成的后训练阶段；即使通用基线已会聊天，也要补出可测缺口并记录数据设计和训练对照。

## 9.1 从通用 checkpoint 到 SFT 行为目标

区分预训练 Base 与 Instruct 起点，说明本项目当前以固定 revision 的 Base 开始主 SFT 分支；用事件复现目标具体说明“要改变的行为”与任务前提。客服建议、信息澄清、角色约束或安全替代需要不同审核标签和独立评估，不把当前动作名称目标扩写成这些能力，也说明 SFT 不会替代偏好排序、verifier、检索或运行时安全门。

## 9.2 构造对话模板和 assistant loss mask

说明 chat template 的 system/user/assistant 边界、工具/流程状态如何呈现、输入历史如何截断，以及 loss 只训练哪些 token。先审计模板化输入的完全重复与冲突标签，再决定样本资格和是否补充可见上下文；审计还要绑定源 manifest/文件哈希，逐行比较筛选后的 source sample ID、动作标签与顺序，确认转换集符合基线资格规则。当前 ABCD raw-action v0.3 的空历史冲突由 v0.4 的 customer-context eligibility 处理，并与线性基线口径对齐。比较完整序列损失、prompt-completion 与 assistant-only mask；解释本项目单一 assistant completion 下后两者目标相同，多轮对话中却不一定相同。核对 prefix 对齐、结束 token、padding 和 labels；避免把 user/context token 当答案训练。

## 9.3 实施全参数小规模 SFT 候选

以锁定 Base checkpoint 建立可恢复训练配置，控制数据、模板、序列长度、batch、优化器、训练步数、精度和保存策略，并确认所有模型参数都参与更新。目标容器预检要报告 PyTorch CUDA 可用性和进程可见设备，将摘要保存到仓库外的新 JSON 文件，便于后续交接复核；实跑命令显式选择 FP16，避免 CUDA 不可用时静默落到 CPU。全参数 SFT 必须有一个真实小规模运行；若 1.5B 在目标设备无法完成，实际尝试缩短序列、减小批次/数据或改用更小 checkpoint，保留 OOM/失败证据后继续找到可运行的全参数分支。不能用后续 LoRA 分支替代此项覆盖。

## 9.4 跑通训练、生成和恢复链路

提供数据 manifest/hash 与运行环境预检、mask 抽查、短 run 与可恢复训练命令，以及 checkpoint 加载生成流程。用短 dev 上的任务损失、JSON 有效率和动作名 exact match 做本任务的流程检查；另记录实际训练样本数、设备与依赖、样本/目标 token 数、吞吐、峰值显存/内存和问题日志。代码执行正常或 dev loss 下降都不能单独证明监督目标有效；全面能力、过拟合和跨任务回归交由第十一章统一评估深入检查。

## 9.5 对照 full-sequence 与 assistant-only 监督目标

本节把本章已准备的两个全参数分支做成可复核的完整 dev 对照：固定 Base/revision、训练数据及样本选择、tokenizer、截断、训练预算与解码条件，完整生成并核对逐条预测和报告血缘。说明两种 mask 的有效标签集合和平均 loss 分母不同，dev loss 不作为横向优劣排名；用同一完整 dev 上的动作 exact match、macro-F1、合法 JSON 与训练成本判断本项目的行为差异。保留任务边界：结果只说明 ABCD raw-action event 复现，不证明客服动作建议正确；比较结论和通用能力/安全回归分开交由第十一章复核。

## 9.6 对照 AdamW 与 GaLore 全参数优化器

将 GaLore 纳入本册的实操清单后，不再以显存瓶颈是否已出现决定“做不做”，而以实际结果决定是否采用。说明它在匹配的线性层梯度上做低秩投影、在低秩表示上维护 Adam 状态，再映回完整权重更新；全参数仍参与训练，因此它不是 LoRA/PEFT。解释 `rank`、`update_proj_gap`、`scale`、目标模块和投影开销；区分优化器状态节省与模型权重、梯度、激活、临时 SVD 工作区的显存。用同一 assistant-only 数据、底座、样本、步数、精度和评估协议分别跑 AdamW/GaLore，完整 dev 比较行为指标、optimizer-state 张量字节、allocated/reserved 峰值、样本吞吐和训练时间。固定包版本并预检目标 `Linear` 层；两支使用不同输出目录，不跨优化器恢复 checkpoint。若目标环境不兼容，保留失败信息并继续尝试兼容小模型/实现。论文中的显存百分比不外推到本项目；GaLore 结果是否晋级由本地测量决定。

## 9.7 检查模板错位与训练失败

从 20 步运行的 64 条零分输出追到原始生成，区分尾文、结构不合格与动作不一致。保持严格计分，单独诊断第一个对象；比较独立的 60 步预算时核对开发样本身份与学习率调度。

按 Qwen assistant end token、role token、padding、causal label shift、loss mask、历史截断、chat template 与 target leakage 排查 loss 异常、重复输出、模型不停止、拒绝泛化或 assistant 只复述 prompt 等失败。比较两种监督目标后，用逐条错例、结构合法率与后续保留能力结果定位问题；决定改标签、模板、训练预算还是保留/淘汰分支时，区分代码执行正常、dev loss 变化与目标行为真正改善。

## 9.8 补齐偏好学习所需的自然语言响应 SFT 支线

解释 raw-action JSON 与 `assistant_behavioral_response` 的接口不兼容；展示 12 条手写合成挑战如何成为 reviewer packet，人工重写 approved target，设置个人学习准入，并按 challenge family 隔离 train/dev/holdout。训练入口采用固定 Qwen2.5-0.5B-Instruct revision，检查 prompt/full token 前缀、assistant 结束 token 和超长行；先跑 preflight、Base dev，再 full-parameter SFT。开发集输出人工 rubric 复核；模型选定后才可用 `--eval-only --eval-split holdout`，且该预测隐藏 approved target。明确当前样本、答案、依赖与 GPU 实验均待审核/目标机验证；此分支是 PPO/RM 接口准备，不代表真实企业安全策略。

当前第十章的 PEFT 对照仍在 raw-action 任务上。响应型 LoRA/QLoRA 与 RM/PPO 之间若出现实际项目需求，应继续扩展接口或调整章节边界，不能把两种任务的比较冒充同一实验。
