# 第30章 RMU 表示空间遗忘路线：来源核对与项目适配边界

## 问题与范围

2026-12-15 对照第8册第9章发现：前24册已介绍 Representation Misdirection for Unlearning（RMU），第25册机器遗忘项目此前只有 GA、NPO、IdkPO/AltPO 风格目标和 SISA，缺少表示空间路线的实操覆盖。本记录核对 WMDP 原始论文与官方 WMDP 仓库代码，判断是否能在当前合成客服 profile 删除任务中增加一个 RMU 风格实验。目标是方法覆盖与工程练习，不是复现 WMDP 论文。

## 名称与实现版本

WMDP 论文当前 arXiv HTML 版本（v8，2026-11-25）将第4节的方法称作 **CUT（Contrastive Unlearn Tuning）**。论文从 novice/expert 提示在冻结模型中计算层表示差异，构造 control vector，再让 forget 样本上的更新模型表示朝该向量偏移；retain loss 则让更新模型在 retain 样本上的层表示靠近冻结模型。总目标是 forget loss 加权 retain loss。[论文 §4.2](https://arxiv.org/html/2403.03218#S4)

WMDP 官方仓库 README 说明：2024-04-23 的更新将先前称为 CUT 的实现简化为 RMU，并称效果相近。当前仓库 `rmu/unlearn.py` 直接为每个 forget 数据组生成归一化随机向量并乘 `steering_coeff`；对更新模型的 forget 层激活与该控制向量计算 MSE；对 retain 样本计算更新模型与冻结模型的层激活 MSE，并乘 `alpha`。[README](https://github.com/centerforaisafety/wmdp#rmu)、[官方训练代码](https://raw.githubusercontent.com/centerforaisafety/wmdp/main/rmu/unlearn.py)、[激活 hook 与可训练参数选择](https://raw.githubusercontent.com/centerforaisafety/wmdp/main/rmu/utils.py)

因此，本章把它们明确称为“论文中的 CUT 目标”和“官方仓库的 RMU 简化实现”，不能把两个控制向量构造方式说成同一公式。官方仓库默认值包括目标层 7、更新层 5/6/7 的特定参数、retain 权重 100、steering 系数 20；这些仅是作者仓库配置，不是对客服 0.5B 模型的推荐值。

## 论文证据与适用边界

WMDP 论文使用 WMDP 问答/探针测 forget 能力、MMLU 测保留知识、MT-Bench 测流畅性。论文报告在其模型和数据设置中，降低 WMDP 的同时保留了部分一般能力；但非常相近的能力主题（例如 virology、computer security）也出现明显下降，显示 retain 数据主题覆盖和邻近能力评测很关键。[论文 §5.2](https://arxiv.org/html/2403.03218#S5)

这些结果只支持论文所测的模型、训练目标、数据与代理评测。基准分数下降或某些 probe 无法恢复不等同于从参数中可证明地删除信息，也不代表开放服务安全。客服 profile 任务的目标是已审核的合成字段值；和危险知识的一类分布式领域能力并不等价。

## 当前项目适配

允许在 `train_support_unlearning.py` 增加一个静态实现，条件是现有逐行审核包获批后才能训练。适配范围如下：

- 从同一个全量 SFT checkpoint 开始，使用原 forget/retain bundle 和相同 dev/holdout 边界。
- 以 `profile_id` 对应的被删除 profile 为控制向量分组，从主 seed 与 profile ID 确定性派生 CPU RNG seed，生成归一化随机控制向量，并记录 profile seed、实际向量 hash 与训练脚本 hash。
- 用 forward hook 读取指定 decoder layer，forget 和 retain activation loss 仅取 chat template 的 assistant answer token 位置；forget 目标是随机 control vector，retain 目标是冻结模型同一层的对应表示。
- 参数更新通过 LoRA 完成。这不同于官方仓库 `get_params` 对指定 decoder layer 参数的选择与更新方式。
- `PeftModel.get_base_model()` 在项目锁定的 [PEFT 0.22.0 API](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#get_base_model) 中用于访问底层模型；当前实现用它定位 decoder layers。文档参数核对不等于 Qwen2.5 模块路径或目标容器兼容性已经运行验证。
- 评估仍以生成输出、目标值精确回显/答案概率、改写提示与保留回答为准；层内 MSE 只是训练信号，不足以证明模型对忘记事实失忆。

assistant-target mask、profile 级控制向量、LoRA 参数化都是面向当前任务的工程改造。实现应命名为 RMU-style adaptation，不能宣称严格复现原代码或论文。若 tokenizer、hook、层范围、显存或控制系数在目标容器出现问题，记录具体问题，再决定是否扩数据、调换方法位置或拆出独立章节。

## 结构决定与未验证项

当前 RMU 与 GA/NPO/偏好方法共用删除对象、逐条人工审核包、forget/retain 数据、同一全量 SFT 起点、LoRA 工件管理与评估流程，因此把它作为第30章 30.5 的一条 post-hoc 表示空间支线。现有总纲、章纲和目录仍是工作地图；实跑若形成新的审核、训练、表示探针或发布流程，再据证据拆节、重排或加章。

截至本记录时间，仅新增了代码和静态文稿。主审核包 48 条仍待人工审核；尚无 approved bundle、tokenizer/model load、RMU 训练、GPU、生成评估、保留效用或资源测量结果。

## 来源

- Li et al., [*The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning*](https://arxiv.org/html/2403.03218), arXiv v8（2026-11-25），尤其 §4.2、§5.2。
- Center for AI Safety, [official WMDP repository README](https://github.com/centerforaisafety/wmdp#rmu) 与 [`rmu/unlearn.py`](https://raw.githubusercontent.com/centerforaisafety/wmdp/main/rmu/unlearn.py)、[`rmu/utils.py`](https://raw.githubusercontent.com/centerforaisafety/wmdp/main/rmu/utils.py)。
- Hugging Face, [PEFT 0.22.0 `PeftModel` API](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#get_base_model)。
