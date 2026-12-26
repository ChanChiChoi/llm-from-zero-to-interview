# 第五章模型与运行环境研究记录（2026-12-08）

## 2026-12-26 · 模板对照

核读 [Transformers 官方模板文档源码](https://github.com/huggingface/transformers/blob/main/docs/source/en/chat_templating.md) 的 add_generation_prompt 及分词说明。模板按模型约定组织消息，不能由模板存在推断模型接受过指令训练。本地脚本先渲染再关闭额外特殊标记，报告保留实际字符串；纯文本分支同时改变分隔方式与回答起始提示，不单独归因。

## 研究问题与范围

核对第25册首轮可迁移运行探针所需的模型身份、Base/Instruct 区别、模型 revision、公开许可证标记、聊天模板接口和 V100 软件栈约束。检索日期为 2026-12-08 UTC；重点核对 Hugging Face 模型卡/API、PyTorch 安装与发行说明、NVIDIA GPU 资料。这里的公开规格不代表模型已在项目容器加载，也不代表任何训练任务已经运行。

## 模型候选与来源支持

| 候选 | 类型与模型卡信息 | 固定 revision | 来源支持与边界 |
| --- | --- | --- | --- |
| `Qwen/Qwen2.5-3B-Instruct` | 指令模型；模型卡记为预训练与后训练阶段、3.09B 参数、32,768 上下文；模型卡许可标记为 `qwen-research` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | [模型卡](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)与[Hub API](https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct)支持其候选身份、规格与 revision。作为 Instruct 起点不等同于从 Base 训练。模型卡的长上下文规格不是本项目默认上下文或本机容量结论。 |
| `Qwen/Qwen2.5-3B` | Base 模型；Hub API 参数总数约 3.086B，模型卡许可标记为 `qwen-research` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` | [模型卡](https://huggingface.co/Qwen/Qwen2.5-3B)与[Hub API](https://huggingface.co/api/models/Qwen/Qwen2.5-3B)支持检查点身份、revision 和许可证标签。`qwen-research` 的使用条件以仓库完整许可文本为准。 |
| `Qwen/Qwen2.5-1.5B` | Base 模型；模型卡记为预训练阶段、1.54B 参数、32,768 上下文；许可标记为 Apache-2.0 | `8faed761d45a263340a0528343f099c05c9a4323` | [模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B)与[Hub API](https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B)支持候选身份、revision、参数和许可标记。模型卡说明 Base 不推荐直接用于对话，可在其上执行 SFT、RLHF 或继续预训练；这不证明该模型适合任何具体业务或硬件。 |

3B Instruct 的模型卡示例用 `AutoModelForCausalLM`、`AutoTokenizer` 和 `apply_chat_template` 加载并生成；其代码说明需要支持 Qwen2 的 Transformers，低于 4.37.0 会出现 `qwen2` 注册错误。Hugging Face 的[聊天模板文档](https://huggingface.co/docs/transformers/main/chat_templating)说明 `add_generation_prompt=True` 用于添加 assistant 回复起始标记；按模板先产生文本再单独 tokenize 时，应遵循模板文档避免重复添加特殊 token。[模型卡](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)只展示 API 用法，不支持本项目质量、显存或吞吐结论。

## V100 与 PyTorch 发行约束

NVIDIA 将 V100 列为 compute capability 7.0；Volta 可用 FP16 Tensor Core 路径，BF16 Tensor Core 支持从 Ampere 起始。参见 [NVIDIA Legacy GPU Compute Capability](https://developer.nvidia.com/cuda/gpus/legacy)、[Transformer Engine 精度说明](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)以及[支持矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)。因此当前 V100 的首轮探针选 FP16；未来训练支持还要逐个检查 optimizer、量化库和训练器的实现，不从精度硬件表推出训练栈已兼容。

PyTorch 官方 [2.11 发行说明](https://github.com/pytorch/pytorch/releases/tag/v2.11.0)说明：从 2.11 开始，cu128/cu129 预编译包移除 Volta；V100 用户可用 cu126 包，或使用仍支持 Volta 的 PyTorch 2.10 cu128。官方[历史版本安装页](https://pytorch.org/get-started/previous-versions/)列出 Linux/Windows 命令：

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

这是与宿主驱动观察相匹配的候选安装命令，不表示已在目标容器中安装成功。PyTorch wheel 自带对应 CUDA runtime；宿主 `nvidia-smi` 的 CUDA 字段不是容器内 CUDA Toolkit 或 PyTorch 编译版本的证明。

本次检索时 Transformers PyPI 最新稳定版显示为 5.27.0，发布时间为 2026-12-07；其 wheel 声明 Python >=3.11。见 [PyPI 发行页](https://pypi.org/project/transformers/5.27.0/)。选用该版本作为本轮探针候选锁定值，仍须在目标容器实际验证与 PyTorch、Qwen2 模型实现的组合；版本号和官方源码/API 均需记录，不能把“最新版”当作兼容证明。

## 后续训练阶段的资源核验入口

- [PEFT LoRA 文档](https://huggingface.co/docs/peft/main/package_reference/lora)说明可训练低秩矩阵大小主要由 rank 与原始权重形状决定，且训练配置需显式指定目标层；因此“用了 LoRA”本身不能确定显存需求。
- [Transformers bitsandbytes 文档](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)将 QLoRA 描述为量化底座并训练 LoRA 权重的方案；其硬件与 CUDA 支持矩阵会随版本更新，须以未来实际选用版本复核。
- [TRL PPO Trainer 文档](https://huggingface.co/docs/trl/main/ppo_trainer)列出策略模型、可选 reference model、reward model 等训练对象；[TRL vLLM integration 文档](https://huggingface.co/docs/trl/main/vllm_integration)说明 colocate 模式的生成引擎与训练进程共享 GPU 显存。此类结构意味着 PPO/GRPO 的资源不能由单个底座权重文件大小推断。

这些资料用于确定后续实测要记录哪些模型副本、训练对象、生成缓存与显存占用，不构成本项目已经选定算法实现、库版本或资源数字的证据。

## 证据边界与待核项

- 规格、revision、许可标签来自模型卡或 Hub API；正式使用前阅读该 revision 的完整 LICENSE。公开许可证标签不替代数据许可，也不自动决定个人项目之外的权利义务。
- PyTorch 官方页面支持 cu128 安装命令和 Volta 发行兼容性说明；本地运行还取决于容器 GPU passthrough、驱动、架构 wheel、GPU 竞争和依赖冲突。
- 探针只评估权重下载/本地加载、单条固定合成提示生成和显存报告。它不测试训练、长上下文、SFT/LoRA/QLoRA、RM/PPO/GRPO、量化、吞吐基准或任务质量。
- 若模型、PyTorch、Transformers、精度或容器发生变化，须用实际环境重新生成运行报告，并据新证据调整模型矩阵、后续章纲和实操路线。

## 2026-12-21 补充：把已用于 RAG/response-SFT 的 0.5B-Instruct 纳入模型矩阵

**研究问题：** 第五章原有候选清单和 `probe_model_runtime.py` 的固定 revision 白名单只有 3B-Instruct、3B Base、1.5B Base；但第八章 RAG 和第九、十章自然语言 response-SFT 已使用 Qwen2.5-0.5B-Instruct。需要补齐它的官方身份与 revision，并区分它和 Base 主训练链的用途。

- **来源：** [Qwen2.5-0.5B-Instruct 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)及[固定 revision 文件树](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2)，检索日期 2026-12-21。
- **来源支持：** 模型卡将它列为经过 pretraining 与 post-training 的 0.49B causal LM，许可标记为 Apache-2.0，并提供 Transformers `apply_chat_template` 加载示例；revision 页面显示完整 commit `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`。这些资料支持将它记为已指令后训练的小模型对照/支线候选。
- **项目用途映射：** 当前固定 revision 已出现在第八章 no-retrieval/BM25 RAG 生成命令、第九章 `assistant_behavioral_response` 训练入口和第十章 response-SFT/后续 PPO 的同起点约定。它与 Qwen2.5-1.5B Base 的 DAPT/raw-action SFT/PEFT 主链属于不同规模、不同后训练起点和不同任务合同；两边结果不能作为“仅改变一种训练方法”的直接对照。
- **边界：** 官方模型卡规格、license tag 与模板示例不证明目标容器已加载成功、训练栈兼容、任务质量、实际多语言能力或安全表现。使用前仍需读固定 revision 的完整 LICENSE；探针运行与训练结果待用户目标容器回传。

## 2026-12-23 正文修订复核

- 复核 V100/Volta（计算能力 7.0）与 PyTorch 预编译包兼容性线索：PyTorch 2.11 起 cu128/cu129 wheel 移除 sm_70，2.10.0+cu128 或 cu126 仍作为 V100 的保守选择；使用前以 torch.cuda.get_arch_list() 是否包含 sm_70 做本地验证。来源：[PyTorch 2.11 release](https://github.com/pytorch/pytorch/releases/tag/v2.11.0)、[previous versions](https://pytorch.org/get-started/previous-versions/) 与此前 NVIDIA/模型卡记录。
- 本轮正文调整把角色、预算、环境与证据层级重组为读者向说明，并引用项目实际 V100 预检/运行记录（progress/book-25-vertical-post-training/book-25-raw-action-sft-empirical-results-2026-12-22.md）说明已观察到的 4×V100 环境；不把探针成功当作训练结论。
