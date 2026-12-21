# 第27章 Model Soups 研究记录

## 研究范围

- **问题：** 前24册第5册第18章提到权重平均 / Model Soups，但第25册简介与后训练覆盖台账此前未登记；判断它是否应进入第25册模型选型实操，以及项目内可以支持到什么范围。
- **检索日期：** 2026-12-16。
- **检索范围：** 回看前24册中 `Model Soups` 的原始出现位置；核对 ICML 2022 原论文页面、作者公开实现及一篇面向工程读者的近期说明。检索词包括 `Model Soups`, `weight averaging`, `fine-tuned checkpoints`, `greedy soup`, `model merge`。
- **去向：** 作为后训练后期的参数组合候选放在第27章模型选择流程中，不新增独立章节。其余模型合并算法不因这条发现自动纳入；继续按前24册术语盘点和项目价值判断。

## 一手来源与可支持主张

### Model Soups 原论文

- Wortsman et al., [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://proceedings.mlr.press/v162/wortsman22a.html), ICML 2022 / PMLR 162。页面摘要说明论文研究从同一预训练模型 fine-tune 得到的多个模型，通过参数平均形成单个模型；介绍 uniform 与 greedy soup，并在 CLIP、ALIGN、ViT-G 及若干 NLP 设置中报告结果。
- **支持：** 这是 fine-tuned checkpoint 之间的权重平均路线；作者报告在其数据、任务和模型设置下可高于单一候选且推理成本保持为单模型。
- **不支持：** 不能推导第25册客服任务会提升，也不能把视觉/NLP论文结果当作 Qwen SFT、DPO/RL 或不同初始化模型的结果。论文实验依赖相关 fine-tune 的参数坐标可直接比较；并非任意架构或任意 checkpoint 都可平均。

### 作者公开实现

- 作者仓库 [`mlfoundations/model-soups`](https://github.com/mlfoundations/model-soups)，README 与 [`main.py`](https://github.com/mlfoundations/model-soups/blob/main/main.py)，访问日期 2026-12-16；分支为可变的 `main`，因此仅作为公开流程示例，未作为固定版本 API 依赖。
- README 将流程分为下载 checkpoint、分别评估、uniform soup、greedy soup 和绘图。实现先按验证分数排序候选，greedy 逐个尝试加入，只有验证集分数提高时才保留。项目实现采用了其公开“先筛组成、再做独立结果评估”的流程思想；第25册会把组成筛选限制在 calibration split，并在独立 dev 和冻结 holdout 上报告，避免把同一批选择数据写成无偏泛化结论。
- **限制：** 该仓库基于 CLIP / ImageNet 任务与旧依赖，并读取其特定 checkpoint 格式；不直接拿来训练或评估本项目的客服模型。

### 工程说明的交叉阅读

- [Everything Happens Handbook: Model Soups](https://www.everythinghappens.org/handbuch/en/7-nlp/model-soups/) 将权重平均解释为对同一基座多个 fine-tune 的参数组合，并区分 uniform、greedy 与 learned soup。该页用于检查概念与实作边界，不承担项目效果证据；关键定义以原论文为准。
- 搜索中另见近期单成分 soup 研究及不同模型合并论文；它们不属于前24册原术语条目的最低闭环，本轮不将其扩成新的第25册方法，后续若项目候选给出明确需求再重审范围。

## 第25册采用的实操边界

- 以第9章全参数 SFT 同一任务/数据合同产生的多个独立完整 checkpoint 为输入，要求同一底座 revision、相同结构/权重键形状、tokenizer、目标任务、监督样本与 loss scope；首轮只改变随机种子，避免把优化器、任务与数据差异混成一个 soup 效果结论。
- 先比较每个单独 checkpoint；构造 uniform weight average，并可按 calibration 分数逐项试加候选形成 greedy soup。选择过程与最终评估必须用不同 split。所有候选须通过相同任务行为、通用回归、安全/过度拒答及资源合同；不能因参数平均成功写入一个 checkpoint 就认定行为更好。
- 新增本地 `merge_model_soups.py` 仅接收可追溯的 full-parameter SFT `safetensors` 工件；它校验训练报告的底座、数据、tokenizer、训练合同、不同 seed 和工件 hash，按 tensor 键/形状平均，并保留父工件 lineage。它不平均 LoRA 因子，不融合 QLoRA、不同模型架构或不同任务目标，也不训练或选出胜者。
- 适用价值是假设：若多个兼容候选在参数空间可平均，部署可仍保留一个完整模型的推理路径；代价包括多个 full checkpoint 的训练/存储、CPU/RAM 和磁盘读写、合并时间以及在校准数据上选组成的过拟合风险。实际质量、速度、内存和成本全部待目标容器运行与项目评估。

## 状态

- **来源证据：** `source-backed`；原论文和作者仓库支持方法机制与其原实验边界。
- **项目实现：** 新增 runner 为静态交付；未在目标容器运行，也未加载 checkpoint、平均权重或进行行为评估。
- **结构决定：** 在第27章增加一个模型合并实操单元，并在简介和覆盖台账登记 Model Soups；暂不新开章节。若目标模型架构、full checkpoint 产物、校准负担或行为评估暴露独立问题，再按证据拆并章节。

## 2026-12-17：Safetensors 依赖与写入边界

- [Safetensors PyTorch API](https://huggingface.co/docs/safetensors/en/api/torch) 的 `save_file` 接口接收 tensor 映射并写入安全张量文件；输入张量需要是稠密、连续的布局。本项目 runner 在保存前检查稠密 strided tensor，并显式调用 `contiguous()`。
- [Safetensors releases](https://github.com/huggingface/safetensors/releases) 将 v0.8.0 列为稳定版本；该版本发布说明保持高层 `safetensors.torch` API 不变。本项目依赖文件因此固定 `safetensors==0.8.0`，runner 会拒绝其他运行时版本，并把依赖文件、runner、PyTorch 与 Safetensors 版本写入合并报告和 lineage。PyTorch CUDA wheel 仍需在目标环境按设备单独安装；合并时还要求本机 PyTorch 版本与每个源 SFT 报告完全一致。
- 代码中的 `--max-shard-size-mib` 用于控制输出 shard 的目标大小，不是 CPU RAM 上限。逐张量平均时会同时占用多个候选张量、FP32 累加器、转换后的结果以及当前输出 shard；峰值内存仍需在目标容器测量。异常时临时 staging 目录会被删除，完成后才将产物目录移到最终路径。
- 这些版本和内存说明只支持实现依赖与资源边界，不构成 checkpoint 兼容、目标机器运行或行为收益证据。
