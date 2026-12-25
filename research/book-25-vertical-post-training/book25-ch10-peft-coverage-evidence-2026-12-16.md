# 第十章 PEFT 覆盖补充：Prompt Tuning、Prefix Tuning 与经典 Adapter

**检索日期：** 2026-12-16  
**范围：** 核对前24册已经出现的参数高效微调术语，并确认第25册 Qwen2.5 raw-action SFT 项目的可运行实现和依赖边界。本文记录公开方法/API证据，不记录本项目训练结论。

## 触发点

前24册第4册《面试高频对比表》明确把 LoRA、经典 bottleneck Adapter、Prefix Tuning 并列比较；第14册还点到 prompt tuning。第25册原 PEFT runner 则只有 LoRA、DoRA、QLoRA、IA3，简介中“adapter”也没有区分经典 bottleneck adapter 和通用 adapter/checkpoint 叫法。因此需要补齐这些曾经出现在书系中的方法，不能把 IA3 当作经典 Adapter 的替代。

## 方法证据

| 方法 | 核心可训练对象 | 本册边界 | 主要来源 |
| --- | --- | --- | --- |
| Prompt Tuning | 输入 embedding 前新增的连续 soft-prompt 向量；底座冻结 | 使用 PEFT `PromptTuningConfig`，固定 20 个 virtual tokens，以 vocabulary-sampled 初始化跑同一 raw-action SFT 和完整 dev；不是普通文本 prompt engineering | [Lester et al., 2021](https://arxiv.org/abs/2104.08691)；[PEFT Prompt Tuning API](https://huggingface.co/docs/peft/main/en/package_reference/prompt_tuning)；[PEFT v0.22.0 release](https://github.com/huggingface/peft/releases/tag/v0.22.0) |
| Prefix Tuning | 注入到每层注意力 KV 路径的可训练 prefix；PEFT 可用 FFN 重参数化 | 使用 `PrefixTuningConfig`、20 个 virtual tokens、`prefix_projection=True`；PEFT v0.22.0 源码明确 prefix cache 路径不支持 gradient checkpointing，所以 runner 要求显式传 `--no-gradient-checkpointing`。Qwen GQA 维度映射有源码适配，但仍需目标容器前向、反向和保存/加载验证 | [Li & Liang, 2021](https://arxiv.org/abs/2101.00190)；[PEFT v0.22.0 Prefix Tuning 文档](https://huggingface.co/docs/peft/v0.22.0/package_reference/prefix_tuning)；[PEFT v0.22.0 GQA 配置适配](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py)；[PEFT v0.22.0 Prefix cache 与 checkpointing 边界](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/peft_model.py) |
| 经典 bottleneck Adapter | Transformer block 中插入降维、非线性、升维和残差模块；底座冻结 | 使用 AdapterHub `adapters` 的 `BnConfig`，单独保存和加载 adapter。与 IA3 的激活向量缩放区分；不通过当前 PEFT `merge_and_unload` 脚本合并 | [Houlsby et al., 2019](https://arxiv.org/abs/1902.00751)；[AdapterHub Bottleneck Adapter 文档](https://docs.adapterhub.ml/methods.html#bottleneck-adapters)；[AdapterHub AdapterTrainer 文档](https://docs.adapterhub.ml/training.html) |

论文报告的 GLUE、T5、GPT-2、BART 等结果属于原论文模型、数据和训练合同，不能外推成 Qwen2.5 客服任务的预期结果。本册只借方法定义和实现接口，胜负、显存、速度和质量以目标容器实测为准。

## 依赖与模型支持证据

- AdapterHub `adapters` v1.2.0 明确新增 Qwen 2、Qwen 2.5、Qwen 3 插件支持，但该版本对应 Transformers 4.51.x。v1.3.0 升级到 Transformers 4.57.x；官方包元数据将兼容范围锁为 `transformers~=4.57.6`。本项目 PEFT 主环境锁定 Transformers 5.27.0，因此不把 `adapters` 1.3.0 安装进该环境。
- 新增独立 `requirements-bottleneck-adapter.txt`，固定 `adapters==1.3.0`、`transformers==4.57.6`、`accelerate==1.12.0`；PyTorch CUDA wheel 仍由目标机器单独选择。与 PEFT 5.27.0 结果横向比较时，必须允许训练协议/运行时差异并标为质量/成本参考，不声称严格同环境控制实验。
- AdapterHub `AdapterTrainer` 通过 `model.train_adapter()` 训练指定 adapter，并提供 checkpoint/reload 工作流；其独立 adapter 保存/加载接口和训练报告已写入第25册 runner。Qwen2.5 架构插件存在不代表本项目中的 causal-LM 前向、loss mask、生成、保存/加载已经成功；这些均待用户目标容器实际运行。

## 本册实现决策与验证状态

1. 在 `train_sft_peft.py` 扩展 `prompt_tuning` 与 `prefix_tuning`，复用原始数据 manifest、assistant-only labels、生成预测、评估和工件 hash。
2. Prompt Tuning 使用 20 个 virtual tokens 与 `SAMPLE_VOCAB` 初始化；Prefix Tuning 使用 20 个 virtual tokens、FFN projection，并在训练前禁用 gradient checkpointing。PEFT 训练结果保留 soft-prompt artifact，不调用权重合并脚本。
3. 经典 bottleneck Adapter 使用独立 runner、独立依赖锁和相同的 raw-action 数据/评估合同。与 PEFT 主环境方法比较时，版本差异和代码来源进入报告合同。
4. 当前是代码与文稿静态交付：没有安装 Adapters 环境，没有加载模型，没有跑预检、训练、评估或 GPU。尚无 API 兼容、质量或资源结论；后续结构是否拆出新章由容器运行、review 争议和正文规模决定。

## 外部资料

- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (2019): https://arxiv.org/abs/1902.00751
- Li & Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation* (2021): https://arxiv.org/abs/2101.00190
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* (2021): https://arxiv.org/abs/2104.08691
- PEFT v0.22.0 Prefix Tuning 文档: https://huggingface.co/docs/peft/v0.22.0/package_reference/prefix_tuning
- PEFT Prompt Tuning API: https://huggingface.co/docs/peft/main/en/package_reference/prompt_tuning
- PEFT v0.22.0 release notes: https://github.com/huggingface/peft/releases/tag/v0.22.0
- AdapterHub v1.2.0 Qwen model support and Transformers version: https://github.com/adapter-hub/adapters/discussions/811
- AdapterHub v1.3.0 release and Transformers 4.57.x compatibility: https://github.com/adapter-hub/adapters/releases/tag/v1.3.0
- AdapterHub bottleneck adapter docs: https://docs.adapterhub.ml/methods.html#bottleneck-adapters
- AdapterHub training docs: https://docs.adapterhub.ml/training.html
- AdapterHub v1.3.0 package dependency metadata: https://github.com/adapter-hub/adapters/blob/v1.3.0/setup.py
