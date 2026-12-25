# 第27章：Task-vector 与 LoRA adapter 合并研究记录

## 研究问题与范围

- **问题：** 第25册已安排同初始化、同任务完整权重的 Model Soups，但项目还可能持有同一底座、面向不同客服专长训练的 LoRA adapters。需要判断是否补充模型合并路线，并区分全模型 task vector 论文方法与 PEFT 因子级 adapter API。
- **检索日期：** 2026-12-17。
- **检索范围：** 核对 TIES-Merging、DARE 的原论文/会议页面，作者 MergeLM 仓库，以及 PEFT v0.22.0 模型合并指南与 `save_pretrained` API。前24册目录、正文、简介和第25册全书目录/正文按 `TIES-Merging`、`DARE`、`task vector`、`task arithmetic` 精确检索；未发现这些术语在前24册出现。第5册第18章出现的是 Model Soups。
- **候选去向：** 作为 Model Soups 之外的兼容 LoRA adapter 组合路线，暂放第27章；它是新增的后训练相邻方法，不标成“前24册术语”。本项目实现限定于 PEFT v0.22.0 的 LoRA adapter 组合，不宣称复现全模型 task-vector TIES/DARE 的张量路径。

## 一手来源与支持范围

### TIES-Merging

- Yadav et al., [TIES-Merging: Resolving Interference When Merging Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html), NeurIPS 2023。论文将参数冗余和不同模型参数符号不一致列为合并干扰来源，提出 Trim、Elect Sign、Disjoint Merge 三步。作者也报告可由验证数据估计符号向量。
- 论文补充材料列出模型合并的共同条件与限制：方法依赖共同初始化和架构；仅合并各自单任务模型形成的多任务模型，可能落后于同时进行多任务训练；可用的合并 checkpoint 选择也不是自动解决的问题。
- [论文 PDF 附录](https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf)用于核对限制，不把论文报告的跨任务实验结果外推到客服项目。

### DARE

- Yu et al., [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://proceedings.mlr.press/v235/yu24p.html), ICML 2024 / PMLR 235。DARE 以共同预训练底座和 SFT 后的参数差分为对象，随机丢弃比例为 $p$ 的 delta 元素，再将保留元素乘以 $1/(1-p)$；作者把它作为单独稀疏化步骤，也把它与 task arithmetic、TIES 等已有合并方法组合。
- 作者的 [MergeLM 仓库](https://github.com/yule-buaa/MergeLM)实现 Average Merging、Task Arithmetic、Fisher Merging、RegMean、TIES-Merging，并说明可将 DARE 与这些方法组合。其依赖（PyTorch 2.0.1、Transformers 4.33.1 等）较旧，因此本项目不把原仓库当作运行依赖。
- 论文中的高 drop rate 和效果数字受其模型规模、任务及评测设置约束；不能据此断言客服 LoRA adapter 或小模型在高丢弃率下保持能力。

### PEFT adapter 实现

- [PEFT v0.22.0 模型合并指南](https://huggingface.co/docs/peft/v0.22.0/developer_guides/model_merging)提供 `add_weighted_adapter()`，支持 `linear`、`ties`、`dare_linear`、`dare_ties` 等组合名，并以 `density` 表示保留权重比例。指南明确提醒，完整模型合并时新增 special token 的 embedding 对齐可能冲突；同一底座 LoRA adapters 可避开该特定 token-index 问题。
- [PEFT v0.22.0 PeftModel API](https://huggingface.co/docs/peft/v0.22.0/package_reference/peft_model)说明 `save_pretrained(..., selected_adapters=...)` 可只导出指定 adapter。
- 同一 API 的 `PeftModel.from_pretrained(model, model_id, is_trainable=False)` 接受由 `save_pretrained` 保存的本地 adapter 目录，并将 adapter 以冻结状态加载供推理；这支持本项目把合并产物送入响应 SFT runner 的 eval-only 重载路径。该 API 说明于 2026-12-18 复核。它只确认所选 PEFT 版本的接口能力，不证明本地容器已成功重载合并产物；仍需记录实际加载日志、adapter hash 与逐项 dev 行为。
- 此 API 在 LoRA 因子上执行框架定义的 adapter 组合。尤其因 LoRA 有低秩分解不唯一性，不能把对 $A/B$ 因子的 `ties` 操作说成与先形成完整模型 delta $BA$ 再运行全权重 TIES 恒等。PEFT 组合结果需按其固定版本实测，并将 API 变体写清。

## 项目适用性与实施边界

- 该路线与 Model Soups 的问题不同：Model Soups 先比较同一任务、同合同、不同 seed 的完整 checkpoint；adapter 合并的候选则是从同一底座训练出的不同任务/专长 LoRA，目标是在一个可加载 adapter 中保留多种行为。
- 项目 runner 采用 PEFT v0.22.0 的 LoRA API，限制同底座 revision、LoRA 类型、rank、target modules、缩放配置及模块覆盖一致，并要求每个源 adapter 有完整的本项目训练报告和匹配的工件 SHA-256。先比较 `linear` 组合基线，再分别执行 `ties`、`dare_linear`、`dare_ties`；DARE 的 mask 依赖随机数，记录 seed，并以多个 seed 对照其方差。
- 项目是技术适配，不声称 PEFT 的 A/B 因子合并等于原论文 full-weight task-vector 实现。若未来需要论文语义一致的全权重 merge，应从同一 base 读取可比的 full fine-tuned checkpoints，显式形成 delta，再对 delta 应用算法，并测量 CPU/GPU 内存与耗时；不能把 LoRA API 的结果替代该路线。
- 评估须分别覆盖每个源专长的任务合同、混合行为和安全/通用回归；不得只给一个综合分。合并成功保存仅说明工件生成，不证明任务能力互补。与最佳单体、base、并行保留多个 adapters 的方案一并记录质量、切片、推理时延、adapter 体积、加载与维护成本。

## 未验证项

- 目标容器尚未检查 PEFT v0.22.0 的实际合并输出、rank/target 兼容性、GPU/CPU 资源或保存后重载。
- 尚无两个已审核、同底座的客服专长 adapter，未生成任何线性/TIES/DARE merge，也无 dev/holdout 行为结果。
- 当前静态实现是项目适配；后续若兼容性/误差表现显示独立工作量，再调整第27章边界或增设章节。
