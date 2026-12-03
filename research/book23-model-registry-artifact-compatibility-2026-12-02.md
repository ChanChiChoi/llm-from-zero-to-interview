# 第 23 册第 38 章研究记录：模型仓库、模型修订与运行时兼容

研究日期：2026-12-02。本文记录本章新核验的资料及其适用范围，不记录章节进度或编辑历史。

## 核心发现

1. **逻辑模型、不可变修订和可变别名要分层。** MLflow Model Registry 将 Registered Model、Model Version、alias、tag 和 lineage 分开；alias 是指向具体版本的可变命名引用，重新指向 alias 会改变后续按 alias 解析的结果。Hugging Face Hub 下载文档也支持把分支/标签解析为 commit hash 并将该修订用于后续下载。发布系统应为部署和训练解析出具体修订身份，再记录实际落到的文件集合。[MLflow Model Registry](https://mlflow.org/docs/latest/registry/)、[Hugging Face Hub revision resolution](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)
2. **Model Card 是发现与说明资料，不能代替仓库版本契约。** Hub Model Card 使用 README 与 YAML metadata，可描述任务、许可证、训练数据、评估结果和用途信息；它利于分享和浏览，但不自动证明文件完整、许可适用于具体业务或 runtime 能成功加载。[Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards)、[Mitchell et al., Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
3. **权重格式与来源可信是两个问题。** Safetensors 是相对 pickle 的张量存储格式；pickle 反序列化可能执行代码。改用 safetensors 可规避这类 pickle 权重反序列化风险，但不能替代文件 checksum、来源/签名校验、权限、供应链检查或自定义模型代码审查。Transformers 文档建议执行自定义 remote code 时 pin 到具体 revision，因为代码本身可能变化。[Safetensors](https://huggingface.co/docs/safetensors/index)、[Hugging Face pickle scanning](https://huggingface.co/docs/hub/security-pickle)、[Transformers: Loading models](https://huggingface.co/docs/transformers/v5.5.2/en/models)
4. **Adapter 是依赖 base model 的派生资产；merge 会改变可用能力和资产形态。** PEFT adapter checkpoint 保存 adapter 权重与配置，其中可记录 base model 标识和 revision；要运行时正确加载需匹配基础模型。`merge_and_unload` 将 adapter 参数合并到 base 权重后会生成完整模型，但不再保留 PEFT 的动态 adapter 操作能力，且不是所有 PEFT 方法或配置都可 merge。[PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)、[Transformers PEFT guide](https://huggingface.co/docs/transformers/peft)
5. **“量化”包含不同资产/加载路径，方法和 runtime 影响能力边界。** Transformers 文档区分加载全精度 checkpoint 时执行量化与加载已预量化 checkpoint；精度降低通常换取更低内存需求，也可能带来准确率、速度和硬件支持的不同权衡。vLLM 文档公开的 quantization/hardware 表明确提示兼容性会随版本变化，模型架构、量化格式、硬件和 runtime 组合需按部署目标实际核验。[Transformers quantization overview](https://huggingface.co/docs/transformers/quantization/overview)、[vLLM quantization](https://docs.vllm.ai/en/stable/features/quantization/)、[vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models/)

## 适用边界

- MLflow、Hugging Face Hub 和 PEFT 是当前核验的具体实现/规范入口；其对象字段和 API 会演进。正文提炼稳定的模型资产治理概念，不把各产品的状态、名称或字段写成通用标准。
- alias 可用于环境/部署目标的灵活路由，但可变引用不能单独作为复现证明；具体部署记录应固定最终解析的 model version、revision 和 artifact digest。
- Model Card 内容可帮助人理解用途、数据、限制和许可证信息；标签或声明本身不是组织层面的授权决定，也不等价于可机读的完整发布门禁。
- safetensors 限定张量序列化内容，不会保证仓库中的配置、tokenizer、代码、预处理、模板或依赖包可信；签名能证明来源身份，不保证来源本身安全。
- adapter 适配依赖的结构与版本，不能只依据 repository name 判断兼容；需要核对精确 base revision、target modules、层结构、tokenizer/config 及目标加载路径。
- 量化质量和性能结论须使用同一模型/任务/评估集/硬件/runtime 及可比较负载测量。通用的固定精度、速度提升或质量退化比例不能从文档概览推出。
- runtime 模型与量化兼容性变化很快，应记录 runtime 版本、设备/驱动、架构实现、模型 revision、格式及实测加载/推理 smoke 结果；公开兼容表不能替代目标环境验证。
