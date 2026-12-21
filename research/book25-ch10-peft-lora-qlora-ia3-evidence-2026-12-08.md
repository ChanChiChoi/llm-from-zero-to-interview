# 第十章 PEFT、LoRA、QLoRA 与 IA3 研究记录（2026-12-08）

## 研究问题与边界

本记录用于决定客服 raw-action SFT 的参数高效分支、依赖锁定、训练设置、checkpoint 和合并验证。检索日期为 2026-12-08 UTC。文档与代码准备不等于目标容器里的包兼容验证或训练；项目运行结论必须等用户返回实际日志、产物和评测。

## 主要来源

| 来源 | 类型/版本 | 支持的决策或事实 | 适用边界 |
| --- | --- | --- | --- |
| Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | 原始论文，2021 | 冻结预训练权重，在 Transformer 层加入可训练低秩矩阵；动机是全参数微调的训练与多实例部署成本 | 论文中的参数、显存与质量比较属于其 GPT/RoBERTa/DeBERTa 实验，不能当成本项目的预期值 |
| Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) | 原始论文，2023 | 通过冻结 4-bit 量化底座反传到 LoRA；论文提出 NF4、double quantization 与 paged optimizer | 论文规模与结果不是 1.5B Qwen/V100 的保证；本项目先固定训练目标和默认 AdamW，paged optimizer 作为独立内存方案记录 |
| Hugging Face PEFT [v0.22.0 IA3 API](https://huggingface.co/docs/peft/v0.22.0/package_reference/ia3)、[v0.22.0 constants.py](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/constants.py) | 官方版本化接口和源码 | IA3 通过可训练向量缩放 key/value 与 feed-forward 激活；该版本对 `qwen2` 映射 `target_modules=[q_proj,v_proj,down_proj]`、`feedforward_modules=[down_proj]` | IA3 不等同于经典瓶颈 adapter。本项目明确采用 IA3 作为一个非 LoRA PEFT adapter 分支；效果仍待训练检验 |
| Liu et al., [(IA)³: Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638) | 原始论文，2022 | IA3 的动机、向量缩放机制及 T-Few 配方来源 | 原论文采用 T0 和 RAFT 等 few-shot 任务；不能据此预测本客服数据的排名 |
| Hugging Face PEFT [v0.22.0 quantization guide](https://huggingface.co/docs/peft/v0.22.0/developer_guides/quantization)、[LoRA API](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora) | 官方版本化文档 | 4-bit 配置、NF4、double quantization、`prepare_model_for_kbit_training`；QLoRA 风格目标覆盖可用 `target_modules="all-linear"` 表达 | API 示例与当前锁定版本一致性仍需容器实跑；同一 target scope 用于 LoRA/QLoRA 首轮比较 |
| Hugging Face Transformers [bitsandbytes guide](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)、bitsandbytes [安装要求](https://huggingface.co/docs/bitsandbytes/installation) | 官方当前文档，检索当日 | Transformers 集成 `BitsAndBytesConfig`；文档列出 NF4/FP4 最低 Compute Capability 6.0，CUDA 版 bitsandbytes 支持 NVIDIA CC 6.0+ | V100 为 CC 7.0，按架构条件具备候选兼容性；容器 CUDA runtime、wheel kernel 和 GPU 可见性仍须实际验证 |
| PEFT [checkpoint format](https://huggingface.co/docs/peft/v0.22.0/developer_guides/checkpoint)、[tuner API `merge_and_unload`](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/tuners) | 官方版本化文档 | adapter 权重与 `adapter_config.json` 独立于底座保存，加载时需匹配底座；支持的方法可合并后导出独立模型 | 特定 method/量化配置是否可安全合并必须按实际版本检查；QLoRA 导出这里加载同 revision 原始全精度底座，不能假定等同量化推理 |
| PyPI [peft 0.22.0](https://pypi.org/project/peft/0.22.0/)、[bitsandbytes 0.50.2](https://pypi.org/project/bitsandbytes/0.50.2/)；Transformers [v5.27.0 setup.py](https://github.com/huggingface/transformers/blob/v5.27.0/setup.py) | 官方发布元数据与源码 | PEFT 0.22 要求 Python >=3.11；Transformers 5.27 要求 torch >=2.6、accelerate >=1.1 并依赖 PEFT >=0.22；bitsandbytes 0.50.2 要求 Python >=3.10、PyTorch >=2.4 | requirements 文件固定 Python 层依赖；CUDA 对应 PyTorch wheel 仍由目标机器单独选择。不能因此宣称安装或运行成功 |

## 本项目实验合同

1. 继续使用第九章固定 Qwen2.5-1.5B Base revision、相同 raw-action train/dev manifest、assistant-only loss、随机种子和短步数起跑；方法分支独立存放，test 不参与训练或选型。
2. LoRA 与 QLoRA 首轮均使用 `all-linear`，先将低秩注入范围保持一致；LoRA/QLoRA 共享 rank、alpha、dropout、batch、step、seed、learning rate 和 AdamW。另可用 LoRA `q_proj/v_proj` 分支检查 target scope，避免把 target-module 差别误作量化收益。
3. QLoRA 加载 NF4、double quant、FP16 compute（V100 候选），通过 `prepare_model_for_kbit_training` 后训练 LoRA。paged optimizer 可以作为内存故障或内存预算单独对照，不混入首轮 LoRA-vs-QLoRA 因果比较。
4. IA3 使用 PEFT v0.22.0 Qwen2 映射，以 key/value 路径和 `down_proj` feed-forward 目标更新可训练激活缩放向量；不把它称为 bottleneck adapter。
5. 报告 trainable/total parameters、train/dev token 口径、loss、JSON 有效率、raw action exact accuracy、macro-F1、训练时间、峰值显存、adapter 大小、种子、数据哈希、模型 revision、软件版本和预测 hash。dev 子集只用于快速筛查，结论需在固定 dev 完整集重评。
6. Adapter 保留为可逆、可继续管理的主要产物。合并脚本重新加载同一 revision 的全精度底座，校验 adapter sidecar，并另行保存 merged model；LoRA/IA3 仍需对比 adapter 与 merged 输出，QLoRA 还要记录全精度底座合并与 4-bit 底座推理数值不一致的风险。

## 未验证事项

- 用户目标容器 Python/PyTorch/CUDA/Transformers/PEFT/bitsandbytes 的实际组合与 `TrainingArguments`/Trainer API 行为。
- Qwen tokenizer prefix mask 在用户模型缓存上的实际预检结果，以及 LoRA/QLoRA/IA3 adapter 注入目标的运行时模块匹配。
- V100 容器对 bitsandbytes 0.50.2 4-bit kernel、NF4 训练、优化器、peak memory 统计和断点恢复的兼容性。
- 三条方法的真实训练曲线、generation 输出、错误切片、训练时间/显存、adapter/merged 加载结果、泛化与遗忘。
- LoRA rank/target modules 和学习率的选择；本记录不预设论文结果会复现在项目数据。

## 2026-12-11 补充：PEFT 目标容器运行时证据

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| PyTorch [`torch.cuda.is_available`](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.is_available.html) | PyTorch 2.15 API 文档，2026-12-11 查阅 | 检查当前 PyTorch 进程 CUDA 是否可用 | `true` 不证明特定模型、bitsandbytes kernel 或训练配置可运行 |
| PyTorch [`torch.cuda.device_count`](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.device_count.html) 与 [`torch.cuda.get_device_properties`](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.get_device_properties.html) | PyTorch 2.15 API 文档，2026-12-11 查阅 | 查询当前进程可见设备数及设备属性 | 受 `CUDA_VISIBLE_DEVICES` 影响；进程内 ordinal 要结合环境变量及容器/主机状态解释 |

基于以上接口，`train_sft_peft.py` 与 `train_sft_behavioral_response.py` 复用第九章 `train_sft_raw_event.py` 的运行时快照，将 Python/PyTorch/Transformers/Accelerate 版本、PyTorch CUDA runtime、`CUDA_VISIBLE_DEVICES`、进程可见设备数、GPU 名称/计算能力/总显存写入 preflight 和最终报告。显式 `--precision fp16` 可阻止 LoRA/IA3 路径在 CUDA 不可用时静默转到 CPU FP32：两条脚本的 dtype 选择都会在加载底座模型前检查并报错。QLoRA 路径还要求实际训练进程可见 CUDA。运行时快照仍只是目标环境诊断，不代替 tokenizer/模型加载、adapter 注入、quantization kernel 或显存峰值实测；所有用户容器兼容项和方法指标继续待运行。

## 2026-12-11 补充：跨 SFT 方法比较的生成合同

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers [Text generation / GenerationConfig](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation) | 官方文档，2026-12-11 查阅；页面说明当前 stable 为 5.27.0 | 生成策略由 `do_sample` 和 `num_beams` 等参数决定，`max_new_tokens` 控制新生成长度，EOS/stop 条件影响停止 | 文档说明 API 参数语义，不证明不同设置对本项目指标的具体影响大小；本项目比较器要求生成条件相同，是为了避免把评测条件差异混入 checkpoint 表现判断 |

源码核查发现 `compare_sft_runs.py` 原先只比较报告中的部分数据/模型字段，未拒绝 partial-dev 报告，也不核验实际生成选择、解码配置和预测文件。共享生成器还把 dataset 总行数误用作已选生成行数，因此 subset 评估可能在 generation metrics 里标成 all-dev。现已改为根据实际选中的 index 数量记录 `selection`/`selected_rows`，并把 greedy 配置与 assistant end token ID 写入 generation report；比较器要求 data 与 generation 两处都确认完整 dev、test 未用、样本数一致，验证预测文件 hash/行数，并将 decode object 纳入合同。此修改由本地脚本事实驱动；官方文档只支持生成参数的作用，不支持本项目效果结论。

评估报告与训练成本报告的来源也需要区分。`--eval-only` 可能另建目录，不能把该次评价的耗时/显存当成原训练成本。raw-action 全参数与 PEFT 脚本现记录 `training_provenance`；完整评估只有在原训练报告能与 checkpoint/adapter 路径、任务/数据身份及相应 PEFT adapter hash 匹配时，才沿用训练耗时和峰值显存。缺少匹配来源时保持空值，比较器显示 `—`。静态实现未在目标容器运行，未验证任何方法指标或资源数值。

## 2026-12-11 补充：checkpoint 与 tokenizer 身份

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| Python [`hashlib`](https://docs.python.org/3.11/library/hashlib.html) | Python 3.11 官方标准库文档，2026-12-11 查阅 | `sha256()` 哈希对象可分块接收字节并用 `hexdigest()` 导出十六进制摘要 | 说明哈希 API，不提供签名、来源认证或抗报告篡改能力 |

该标准库接口可用于计算文件或目录的内容摘要；具体目录编码、相对路径纳入规则和工件关联逻辑属于项目实现选择，不是 Python 文档规定。摘要仅能在拿到可信参考摘要时用于检查字节一致，不能单独证明来源真实性、文件用途或模型质量。

## 2026-12-15 补充：横评训练样本选择血缘

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| MLflow [Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/) | 官方文档，2026-12-15 查阅 | Dataset 元数据包含自动计算的 digest 和 source lineage，并可在 run 中记录 training/validation/testing 等数据输入 | 文档介绍 MLflow 的追踪能力，不说明本地比较器实现，也不证明 hash 相同即可排除所有实验混杂 |
| Hugging Face Datasets [The cache / Fingerprint](https://huggingface.co/docs/datasets/v2.17.0/en/about_cache) | 官方 v2.17.0 文档，2026-12-15 查阅 | 数据 fingerprint 从 Arrow table/file 状态开始，后续会组合先前 fingerprint 与变换 hash；`map` 函数及参数参与 fingerprint 更新 | 说明 Datasets 缓存 identity，不替代项目 split lineage、审批记录或实际训练样本数；不可哈希变换可能触发随机 fingerprint |

表格标签补充：基座评估也没有训练样本，但不视为缺失微调血缘；比较器会在满足 Base 身份条件时标成“基座”。只有无法关联源训练报告的微调分支才标成“未核验”。

为避免把当前抽样实现本身当作永远不变的前提，raw-action 全参数与 PEFT trainer 现直接把按输入顺序序列化的所选 `sample_id` 列表写入 `data.train_sample_ids_sha256`；eval-only 只能从匹配训练报告继承。横评合同同时要求该 hash 与来源数据 hash、实际行数和上限一致。该哈希能识别被记录的 ID 序列，不证明标签正确、样本内容不变或训练过程可复现；数据文件与 lineage hash 仍需共同检查。

本项目横评的训练数据选择合同是工程决策，不声称来自以上框架的标准：对每份 `current_run`/`linked_source_run` 报告，比较 manifest SHA-256、train JSONL 与 lineage SHA-256、实际训练行数及 `max_train_samples`。`load_records` 依 lineage 的 `sample_id` 稳定选取限额样本，因此同一数据身份和限额可核对所选样本集合一致。两个及以上可核验训练分支若合同不一致，比较器拒绝出表。`training_provenance=unavailable` 的评估可以保留 dev 质量数字，但标为“未核验”，不把它纳入已匹配训练样本的结论；当前 Base dev 对照也属于此类。旧报告若缺这些字段应重新训练/评估，或仅作未核验的质量参照。该静态改动没有训练指标、目标容器结果或方法优劣结论。

## 2026-12-15 补充：横评核验训练预算与运行环境

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers [`training_args.py`](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/training_args.py) | 官方固定 v5.27.0 源码，2026-12-15 查阅 | `TrainingArguments` 将 `max_steps`、per-device batch、gradient accumulation、learning rate、scheduler/warmup、optimizer、weight decay、Adam beta/epsilon、gradient norm 和混合精度作为可配置训练项；多设备时有效 batch 还取决于设备数；该版本按 PyTorch 版本可能选不同 optimizer 默认值 | 源码列明 API 与默认，不证明不同值对本项目效果的方向或幅度；跨方法合同及严格比较规则是项目决定 |

此前比较器核对数据血缘和完整 dev 评估，却没有验证多方法之间的训练步数、有效 batch、学习率、优化器与运行软件/设备是否一致。现有 LoRA/QLoRA/IA3 首轮命令大体使用相同短步预算、batch/累积、learning rate 和 AdamW，但仅看旧 run report 不能确认 scheduler、warmup、weight decay、Adam 参数、精度或实际完成步数。项目因此在 raw-action 与 PEFT trainer 中显式设置并记录共同控制项，增加实际 `global_step` 和完整训练时 runtime snapshot；eval-only 报告从已匹配的训练源继承这些训练身份字段，而顶层 runtime 仍表示本次评估环境。

默认比较合同逐项核对可验证训练分支的实际/配置步数、训练样本选择、micro-batch/累积、学习率、优化器、scheduler/warmup、Adam beta/epsilon、weight decay、gradient clipping、seed/data seed、gradient checkpointing、序列长度、实际 dtype、关键训练依赖版本、CUDA runtime 与设备清单。LoRA rank/target、QLoRA quantization 等方法处理变量不进入共同协议。训练协议不同则拒绝作为方法横评；显式 `--allow-training-protocol-difference` 只输出带逐支合同的质量/成本参考，提示不可归因，并且不能与 loss-scope 特殊对照选项组合。静态实现和命令尚未在用户目标容器执行，没有实际训练协议核验、质量指标、兼容性或方法排名结论；旧报告需按新 runner 重新训练/复评或只作未核验参考。
