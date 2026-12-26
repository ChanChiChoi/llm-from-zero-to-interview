# 第九章：监督微调实操研究记录（2026-12-08）

## 2026-12-26 · 输出尾文诊断

[Python JSONDecoder.raw_decode](https://docs.python.org/3/library/json.html#json.JSONDecoder.raw_decode) 返回值与解析结束位置。另行检查非空尾文只用于诊断，不能代替训练器 parse_action_name 对完整字符串、单键对象和非空动作名的要求。是否符合实际菜单仍是另一项检查。

## 研究问题与范围

为客服项目的第一条 SFT 训练支线核验：示范数据怎样把预训练语言建模能力转为任务行为；对话模板与 causal-LM labels 怎样配合；prompt/completion、assistant-only 与完整序列损失的关系；训练结果应如何同时检查任务输出和一般能力保留。检索日期为 2026-12-08 UTC。研究用于编写第九章、检查现有 prompt-completion 转换器并准备小模型训练脚本；不表示项目已经完成 SFT。

## 直接来源与支持边界

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)；OpenAI 的[方法说明](https://openai.com/index/instruction-following/) | 2022 原始研究与作者机构说明 | InstructGPT 先用人工期望行为示范训练 supervised baselines，再基于偏好比较训练 reward model 与 PPO；作者也报告仅对客户任务做对齐可能造成其他任务退化，说明 SFT/对齐收益须与保留能力一并评估 | 该工作使用 GPT-3 系列、大规模人工数据及后续 RLHF；不能推出本项目小模型或 ABCD 标签会带来相同收益，也不能把后续 RLHF 的结果归因于 SFT 单阶段 |
| Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating) | 官方 Transformers 当前文档；检索时在线文档 | 模型各自的 chat template 把结构化 role/content 消息渲染成模型控制 token；训练通常不附加生成用的 assistant 起始提示；若先渲染文本再 tokenize，要避免重复加入 special tokens；直接以 template tokenization 可减少该类错位 | 文档示例使用其他模型/数据；Qwen2.5 的实际模板仍须由固定 revision tokenizer 在目标环境打印或检查 |
| Hugging Face, [TRL SFTTrainer v1.7.0](https://huggingface.co/docs/trl/v1.7.0/en/sft_trainer) | 官方 TRL 版本化文档 | 区分 prompt-completion 的 `completion_only_loss` 与对话格式的 `assistant_only_loss`；assistant mask 需要 chat template 的 `{% generation %}` 标记；文档建议 Qwen2.5-1.5B 的对话结束标记使用 `<|im_end|>` | 本项目首轮实现使用 Transformers Trainer 和显式 prefix mask，不把 TRL 的动态 API 当作依赖；官方提示仍适合核对 mask 与 stop-token 语义 |
| Hugging Face, [Supervised Fine-Tuning course unit](https://huggingface.co/docs/course/main/en/chapter11/3) | 官方课程材料与运行范例 | 展示从消息数据、模型模板到 SFT 配置、日志、保存与 evaluation 的实际工作组件，可作为教程层面的工程组织参照 | 课程示例是较小的 SmolLM 模型和公开训练数据，不提供本项目的超参数、运行时长或质量保证，也不证明该教程顺序对所有读者更优 |
| Hugging Face, [Alignment Handbook SFT recipe](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm3/sft/sft.yaml) | 公开工程配置 | 真实 recipe 显式记录 assistant-only loss、packing、精度、gradient checkpointing、学习率、步数/epoch、保存和报告设置；这些都是复现实验需要记录的配置维度 | 该 recipe 面向另一模型/数据规模、设备和工具链；不能将其长上下文、packing、精度、步数或学习率直接移植到 V100 的 1.5B 实验 |

## 对项目讲解和实现的约束

1. SFT 使用有目标示范训练模型复现指定行为。它适合补充 prompt 中无法稳定诱导的格式、任务程序或角色行为，但标签本身若有歧义/错误，参数更新会放大这种监督；它不自动提供偏好排序、规则验证、拒答治理或工具执行能力。
2. causal LM 仍在整个序列上做 next-token prediction；损失 mask 决定哪些位置的 label 参与平均。对当前单条 `prompt` 加一条 assistant `completion` 的数据，completion-only 与 assistant-only 会覆盖同一段 assistant completion；若多轮对话含有历史 assistant/tool 内容，二者的目标区域可能不同。
3. 不能只依据 JSON 字段名相信 mask 正确。要用当前 tokenizer template 渲染 prompt 与 prompt+completion，核对生成前缀是否一致，再检查 `labels=-100` 的位置以及 assistant 结束 token 是否仍参与目标。若模板无法提供 assistant 区域 mask，显式计算边界或使用经过版本核对的框架行为；不能默认为任何 chat template 都支持 assistant-only loss。
4. 训练 loss 与生成任务指标不是一回事。SFT 至少应报告固定 train/dev、checkpoint 与样本/模型 hash、损失口径、任务输出指标和一次 before/after 对照；语言模型或能力保留评估还需相邻章节按统一基准单独完成。比较 full-sequence 与 assistant-only 时，因非屏蔽目标 token 数不同，二者的平均 loss 不能直接当作同口径优劣指标。
5. 本项目现有 `raw_action_event` SFT 监督复现 ABCD 记录中的 action name，且输入条件已知下一记录是 action event。它不是获批的客服菜单建议，也不是对外客服自然语言回复。训练行为不应被写成业务策略学习。

## 检索记录

- 平台：ACM/ACL 论文入口、OpenAI 官方研究页面、Hugging Face 官方文档/课程/GitHub 工程仓库。
- 关键词：`InstructGPT supervised fine-tuning demonstrations alignment tax`; `Transformers chat template training add_generation_prompt special tokens`; `TRL SFTTrainer assistant_only_loss completion_only_loss Qwen2.5`; `Hugging Face SFT course evaluation recipe`; `alignment-handbook SFT config assistant_only_loss`。
- 方法定义与结论优先核对原始论文及作者机构说明；接口和模板行为引用指定版本官方文档；课程与工程配置只用于呈现实际工作构件和组织方式。
- 未验证：当前用户容器 Transformers/PyTorch 与脚本 API 的兼容性、tokenizer prefix mask 实际输出、训练是否收敛、dev action accuracy 是否改善、对通用能力/安全/人设是否产生回归。

## 2026-12-11 补充：目标容器运行时可见性

为避免把宿主机显卡列表误作训练进程可用能力，补查了以下官方接口：

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| NVIDIA, [`nvidia-smi` 文档](https://docs.nvidia.com/deploy/nvidia-smi/) | NVIDIA 官方工具文档 | 该工具可查询设备、内存、利用率与进程状态等主机/设备信息 | 不能单独证明某个 Python 环境的 CUDA runtime 或 PyTorch CUDA API 可用 |
| PyTorch, [`torch.cuda.is_available`](https://docs.pytorch.org/docs/main/generated/torch.cuda.is_available.html) | PyTorch main API 文档，2026-12-11 查阅 | 返回当前 PyTorch 环境的 CUDA 可用布尔值 | true 仍不证明指定模型/训练算子、依赖组合或显存预算可运行 |
| PyTorch, [`torch.cuda.device_count`](https://docs.pytorch.org/docs/main/generated/torch.cuda.device_count.html) 与 [`torch.cuda.get_device_properties`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.get_device_properties.html) | PyTorch 2.15 API 文档，2026-12-11 查阅 | 查询当前进程可用设备数量及设备属性 | `CUDA_VISIBLE_DEVICES` 会改变进程可见集合和进程内编号；仍需记录该环境变量并对照宿主机工具输出 |

上述来源支持在实际训练 Python 环境内单独记录 CUDA 状态和可见设备；这是环境诊断，不替代模型加载、训练 preflight 或运行评估。本项目据此让 `train_sft_raw_event.py` 的 data/mask preflight 同时输出 Python、PyTorch、Transformers、Accelerate、CUDA 与可见设备字段；主机驱动/进程情况继续由目标容器内的 `nvidia-smi` 记录。对 Base 评估与训练示例显式使用 `--precision fp16`，从而在所选 GPU 路线上，CUDA 不可用时于模型权重加载前失败。

## 2026-12-15 补充：不同 SFT loss scope 的比较口径

研究问题是：full-sequence 与 assistant-only 监督在同一任务中怎样公平比较，以及哪类指标不应直接并列。

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers [`loss_utils.py`](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/loss/loss_utils.py) | 项目固定版本 v5.27.0 源码 | `ForCausalLMLoss` 将 labels 按 causal 语言模型规则移位，并把 `ignore_index` 交给交叉熵；第九章的 mask 会决定哪些移位后的目标保留 | 固定版实现证据，不证明本地脚本或目标容器已实跑 |
| PyTorch [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) | PyTorch 2.15 官方 API 文档 | class-index 目标的默认 `mean` reduction 对非 `ignore_index` 目标取平均，忽略项不进入损失或梯度 | 文档定义该 loss reduction，不直接评价 SFT 方案的行为质量 |

**推论与适用边界：** full-sequence 和 assistant-only 使用的有效 label 集合不同，因此其平均 token loss 的分母也不同；把两个 loss 数值直接横排不能单独判断哪个监督目标更好。若任务、Base revision、评估样本、tokenizer、截断、停止 token、解码和训练预算都固定，可以比较两支模型在同一 dev 输入上生成的 exact action accuracy、macro-F1 与合法 JSON 率；这是由共享评估目标推得的项目比较设计，不是上述来源声称某种 SFT scope 更优。任务生成指标仍只反映 ABCD raw-action event 复现，不等于业务动作建议正确性。

- 检索日期：2026-12-15 UTC；平台：Hugging Face GitHub 固定 tag、PyTorch 官方文档。
- 检索词：`Transformers v5.27.0 ForCausalLMLoss ignore_index shifted labels`; `PyTorch 2.15 CrossEntropyLoss mean non-ignored targets`。
- 未验证：两种 loss scope 在当前目标机器上的训练兼容性、生成质量、资源差异或通用能力影响；需等用户运行两条独立 SFT 分支并完成完整 dev 评估。

## 2026-12-18 补充：训练预检中的全局空闲显存快照

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| PyTorch [`torch.cuda.mem_get_info`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html) | 官方 PyTorch 2.10 API 文档，2026-12-18 查阅 | 对指定 CUDA device 返回 `cudaMemGetInfo` 的全局 free memory 与 total memory，单位为字节 | 这是单次查询的设备状态，不能预留资源，也不证明稍后启动时的空闲量或给定模型/训练配置可运行 |

**项目应用与推论：** 现有运行时快照记录 CUDA 可用性和设备总容量，但无法解释同一卡在预检时已被其它进程占用的情况。因此 raw-action SFT、PEFT 和 response-SFT 的 preflight JSON 增加独立 `gpu_memory_snapshot`，记录 UTC 时间戳、进程可见卡编号/名称和 PyTorch 返回的全局 free/total。它与稳定的 `runtime` 身份字段分开，避免把不同时间的空闲显存值误当作训练协议差异。建议在正式训练前重新检查 `nvidia-smi`；训练报告已有的本进程 peak allocated/reserved 指标仍用于复盘实测资源，不能由启动前 free-memory 快照替代。

- 检索平台与关键词：PyTorch 2.10 官方 API 文档；`torch.cuda.mem_get_info free total CUDA 2.10`。
- 未验证：目标容器运行该查询的权限/驱动兼容、preflight 输出、训练能否装入显存及资源峰值；这些仍须在用户实际训练环境验证。

## 2026-12-18 补充：区分设备空闲量与 PyTorch 分配器峰值

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| PyTorch [CUDA semantics / Memory management](https://docs.pytorch.org/docs/2.10/notes/cuda.html#memory-management) | 官方 PyTorch 2.10 文档，2026-12-18 查阅 | caching allocator 会保留未被 tensor 使用的缓存块；`memory_allocated`/`max_memory_allocated` 监控 tensor 占用，`memory_reserved`/`max_memory_reserved` 监控 allocator 管理总量；`empty_cache()` 只释放 unused cached blocks；`max_split_size_mb` 仅在 native allocator 下有意义，且建议仅在 OOM 且观察到大量 inactive split blocks 时作为最后选择 | 文档描述 PyTorch allocator 指标和设置，不诊断某个本地 OOM；reserved 与 allocated 的差值本身不能证明碎片化，也不等于可用总显存 |

**项目解释：** preflight 的 `gpu_memory_snapshot` 给出模型加载前某一时刻的设备 global free/total；成功 run report 的 peak allocated/reserved 则描述该进程运行过程中的 allocator 高水位。它们回答不同问题，不能互相替代。出现 OOM 时还要记录失败阶段；若异常发生在 run report 写出之前，报告峰值可能缺失，应保留完整进程日志和失败前后 `nvidia-smi`，不从另一轮成功运行补值。第九章据此说明只有拿到 allocator 统计中的 inactive split blocks 证据后，才尝试调 `max_split_size_mb`，并将其作为独立实验。

- 检索平台与关键词：PyTorch 2.10 官方 CUDA semantics 文档；`PyTorch CUDA memory allocated reserved empty_cache max_split_size_mb`。
- 未验证：本项目目标容器中的 allocator backend、失败时指标可读取性、OOM 是否由碎片引起或环境变量是否改善训练；须以实际失败 trace 与后续同条件实验判断。

## 2026-12-18 补充：CUDA OOM 异常与失败旁路报告

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| PyTorch [`torch.cuda.OutOfMemoryError`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html) | 官方 PyTorch 2.10 API 文档，2026-12-18 查阅 | 定义设备内存不足时抛出的异常类型；runner 可专门捕获该类异常并执行诊断写入 | API 定义不保证每类 CUDA/驱动 OOM 都以该 Python 类型暴露，也不保证异常后所有 CUDA 查询仍可用 |
| PyTorch [CUDA semantics / Memory management](https://docs.pytorch.org/docs/2.10/notes/cuda.html#memory-management) | 官方 PyTorch 2.10 文档，2026-12-18 查阅 | `memory_allocated` / `memory_reserved` 提供当前 allocator 计数；`max_memory_allocated` / `max_memory_reserved` 提供高水位读数 | OOM 后这些查询可能不可用；高水位受最近一次显式 reset 影响，需与报告中的 reset 阶段一起解释 |

**项目实现与推论：** raw-action 全参数 SFT、PEFT、response-SFT 与 DPO runner 共用 `cuda_oom_reporting.py` 中的捕获装饰器。它在 `torch.cuda.OutOfMemoryError` 时尽力把失败阶段、解析参数、非文本数据/模型摘要、allocator 当前计数和报告峰值、全局 free/total 采样、实际入口脚本及共享 helper 的 SHA-256 写入输出目录下唯一的 `cuda-oom-failure-<UTC>-<PID>.json`；诊断读取单项失败会记入报告而不吞掉原 OOM。装饰器随后重抛原异常，保留非零退出及终端 traceback。side report 不能替代 stdout/stderr、preflight 文件和失败前后的容器内 `nvidia-smi`；非 `OutOfMemoryError` 的 CUDA/驱动问题不会被归类为该报告。

- 检索平台与关键词：PyTorch 2.10 官方 API 与 CUDA semantics 文档；`torch.cuda.OutOfMemoryError`; `PyTorch memory_allocated reserved max_memory_allocated`。
- 未验证：异常捕获与 JSON 落盘在目标容器的实际行为、OOM 后各诊断项可用性、runner 各阶段标签准确度及训练故障恢复；仅做静态代码审阅，需由用户在目标容器运行并回传日志。
