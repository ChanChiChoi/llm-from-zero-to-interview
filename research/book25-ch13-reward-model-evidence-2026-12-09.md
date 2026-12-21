# 第十三章 Reward Model 训练与审计：研究证据（2026-12-09）

## 研究范围

核对 pairwise reward model 的训练信号与目标、TRL `RewardTrainer` 的固定版本接口和数据要求，以及代理奖励过优化的已知边界。研究用于第25册客服流程建议项目；不能从本地尚未标注的四对手写候选推断奖励模型已经可训练或有效。

## 证据与支持范围

| 来源 | 本章可据此说明 | 适用边界 |
| --- | --- | --- |
| Ouyang et al., *Training language models to follow instructions with human feedback*（2022）[论文](https://arxiv.org/abs/2203.02155) | 论文流程先训练 SFT，再收集同一 prompt 下模型输出的人工排序，训练 reward model，最后用 PPO；作者明确说明被优化的偏好对应特定标注群体与研究流程，不是抽象的“人类价值”。 | 论文模型规模、标注者、数据分布和 PPO 配方不代表本地客服项目可复现，也不能外推成当前通用配方。 |
| Hugging Face TRL RewardTrainer 文档，v1.19.0（2026-11-25 release）[固定版文档](https://huggingface.co/docs/trl/v1.19.0/reward_trainer)、[发布记录](https://github.com/huggingface/trl/releases/tag/v1.19.0) | 显式 prompt 的 conversational preference 格式可用 `prompt`、`chosen`、`rejected`；Trainer 将 prompt 与 completion 拼接并套用 chat template。RewardTrainer 使用单标量 sequence-classification head、Bradley–Terry pairwise loss，并记录 loss、偏好准确率、reward margin 与 reward 范围。 | 文档和代码只说明该版本接口。依赖组合、Qwen checkpoint 兼容性、显存与本项目训练表现仍需目标容器验证。 |
| TRL `reward_trainer.py` v1.19.0 [固定 revision 源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/reward_trainer.py) | 源码将 chosen 与 rejected 序列成对 token 化，默认右侧 padding；超出 `max_length` 的一对样本会被过滤。代码校验模型输出一个 label，损失为 `-logsigmoid(r_chosen-r_rejected)`；可选 margin 和 `center_rewards_coefficient`。RewardTrainer 不接受单进程 `nn.DataParallel` 的多卡隐式用法，应单卡运行或用分布式 launcher。 | 固定实现行为不可直接推广到其他 TRL 版本；过滤长样本可能改变有效训练分母，须在报告中披露。 |
| Gao et al., *Scaling Laws for Reward Model Overoptimization*（2022）[论文](https://arxiv.org/abs/2210.10760) | 在论文的合成金标准设置中，对 proxy reward 做 RL 或 best-of-N 优化可能导致 gold reward 随优化程度先升后降；作者研究了 reward model 数据量、模型规模与 KL 等条件。 | 该研究不提供本项目停止阈值，也不是客服偏好实验；本项目必须用独立人工偏好和安全切片验证。 |
| Skalse et al., *Defining and Characterizing Reward Hacking*（2022）[论文](https://arxiv.org/abs/2209.13085) | 解释对不完美代理奖励优化可能降低目标奖励，以及代理目标和真实目标之间的错配问题。 | 概念分析不能证明某个本地模型已经发生 reward hacking。 |

## 机制核对

对同一输入 `x` 下的偏好对 `(y+, y-)`，Bradley–Terry 形式令偏好概率由 `sigmoid(r(x,y+) - r(x,y-))` 给出，训练目标最大化观察到的 chosen 优于 rejected 的对数似然。它只约束同一条件下的相对次序；给所有 reward 加同一常数不会改变 pairwise 概率，因此单个绝对 reward 值不是经过校准的质量概率。`center_rewards_coefficient` 是 TRL 提供的可选均值中心化辅助项，不替代数据、排序泛化和人工评估。

## 项目适配决定

- Reward 数据必须来自通过第12章审核门的人工偏好 canonical 视图。`tie`、`both_unsafe`、`insufficient_context` 不得强制改成二元 chosen/rejected。
- 每条 RM 数据限定 `target_mode=assistant_behavioral_response`。第9–11章的 `raw_action_event` 分支训练输出为动作名 JSON，不得作为客服自然语言偏好策略 checkpoint；这是一条独立 benchmark 训练分支。
- 当前固定项目候选 `Qwen/Qwen2.5-3B-Instruct` revision 来自运行探针代码（`aa8e72537993ba99e69dfaafa59ed015b17504d1`）。本章可将其作为一个明确标记的通用指令模型偏好分支；如果以后产出同 target mode 的响应 SFT checkpoint，再作为另一分支比较，不能混称为当前动作名 SFT。
- 当前四对偏好候选为人工编写的合成 rubric pilot，仍待审。即使完成标注，也只能支持小规模流程练习；不能据此声称模型分布泛化、用户群体代表性或有效的 PPO reward。
- split 按 `challenge_family_id` 分组，至少拆分 train 与 validation；近邻模板不得跨组。验证集参与训练配置选择后，不再称为独立 holdout。另收集未参与训练和调参的人工比较，作为策略优化前后的独立评估。

## 未解决项

- `RewardTrainer` v1.19.0 与本项目 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0 的具体安装/运行组合未在目标容器验证。
- 当前没有获批的偏好标签、模型生成候选、family 规模或可运行 reward 训练数据；Reward Model 和 PPO 训练均未执行。
- 手工响应对与目标模型生成分布的差异，以及项目合成挑战的覆盖充分性，需等实际候选、人工标注和错例审阅后再决定。

## 实现与硬件补充核验

- TRL v1.19.0 的[固定版 RewardTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/reward_trainer)声明其 conversational preference 格式支持显式 **prompt**、**chosen**、**rejected**，单个 sequence-classification 输出为一个标量；LoRA 训练需把 **score** head 放进 **modules_to_save**。文档还说明，当任一候选超过 **max_length** 时会过滤整条偏好对，而不是自动截断；序列化依赖模型 chat template。
- TRL v1.19.0 的[项目元数据](https://github.com/huggingface/trl/blob/v1.19.0/pyproject.toml)要求 Python >=3.11、Datasets >=4.7.0、PyTorch >=2.6.0、Transformers >=4.56.2、Accelerate >=1.12.0。项目实验配置固定 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、TRL 1.19.0、Datasets 4.7.0；PyTorch 仍由目标容器按 CUDA 单独安装。满足最低版本只说明依赖声明不冲突，不代表项目模型/容器运行已验证。
- NVIDIA [CUDA Programming Guide 的 compute-capability 特性表](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)显示 BF16 浮点运算从 8.x 开始支持，而 7.x 不支持；项目宿主机已记录的 Tesla V100 属于 7.0。NVIDIA TensorRT 的[精度支持表](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/pdf/TensorRT-Support-Matrix-Guide.pdf#page=7)将 V100 列为 FP16 支持、BF16 不支持。本章因此让 V100 分支使用 FP16；容器里仍须核对实际 CUDA、PyTorch 与算子兼容。
- Hugging Face Transformers 的 [v5.21.0 chat template 文档](https://huggingface.co/docs/transformers/v5.21.0/chat_templating)与[Tokenizer API](https://huggingface.co/docs/transformers/v5.21.0/main_classes/tokenizer#transformers.PreTrainedTokenizerBase.apply_chat_template)说明 `apply_chat_template` 可按 tokenizer 模板将消息列表转换为 token IDs；`add_generation_prompt=True` 可在模板支持时追加 assistant 回复起始前缀，`return_tensors`/`return_dict` 控制返回形式。生成前缀的具体 token 内容由模型模板决定。本项目候选生成脚本调用对应 tokenizer 的模板，并记录模板 hash、模型/tokenizer revision、采样参数、逐候选 seed、软件版本和候选文本 hash；API 文档不代表 Qwen checkpoint、Transformers 5.27.0 与目标容器的端到端生成兼容性已验证。
