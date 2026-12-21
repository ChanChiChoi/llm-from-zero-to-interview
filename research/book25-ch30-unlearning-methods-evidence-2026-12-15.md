# 第30章遗忘路线补充：AltPO、IdkPO 与 SISA

## 检索问题与范围

- 检索日期：2026-12-15。
- 问题：前24册第8册第9章已经纳入的 AltPO、SISA 如何补入第25册遗忘实操；理解 AltPO 与 NPO 的差异时是否需要跟踪 IdkPO。
- 范围：只核对相关方法原论文的目标、数据/模型设置和适用边界；不把论文成绩外推成当前客服项目效果。
- 主要资料：AltPO 原论文 HTML 与 SISA 原论文 HTML；NPO 原论文用于核对负偏好路线的前置目标。

## AltPO：在忘记提示上提供可用的正向替代答案

AltPO 将 forget prompt 的原答案作为 rejected，将针对同一 prompt 构造的、合理且与目标事实不同的 alternate answer 作为 chosen，使用 DPO 风格的相对偏好目标；论文还在 retain 数据上加入 NLL，以限制非目标效用下降。论文建议生成多个 alternate labels，避免模型对单个替代答案过度确信。标签可由未见过 forget 数据的模型生成，以降低替代答案意外泄露原内容的风险。

- Mekala et al., [*Alternate Preference Optimization for Unlearning Factual Knowledge in Large Language Models*](https://arxiv.org/abs/2409.13474)，COLING 2025。
- 核验位置：§2.3（GA、NPO、IdkPO 与偏好目标背景）、§3（alternate labels、AltPO loss、多标签）、§4（Forget Utility 与 Cleanness Indistinguishability）、§6（实验和消融）、§8（限制）。
- 作者在 TOFU 的虚构作者问答上评估 AltPO，主要实验使用 Llama 2 7B，并提供 Llama 3.2 3B 补充实验。其结果只支持所报告模型、数据、指标与训练条件下的观察。
- 论文明确限制于以问答表示的事实知识遗忘；它没有规定所有遗忘任务的理想输出行为，也未证明某个生成的假事实就是合适的替代答案。将其用于客服隐私场景时，替代答案必须经过单独审核，不能用另一个编造的客户值替换待删除值。

## IdkPO：固定“我不知道”目标作为相邻基线

AltPO 论文把 IdkPO 作为相关基线：使用 DPO 风格目标，将固定的“I don't know”类答复作为正向偏好、遗忘答案作为负向偏好，再加入 retain-set 监督。论文指出，固定且与 prompt 无关的答复可能不符合具体问题语境；这一分析构成对照 prompt-relevant alternate answer 的动机。

- 来源仍为 [AltPO 原论文](https://arxiv.org/abs/2409.13474) §2.3 与 §3；IdkPO 不是第8册第9章单独列出的术语，而是本次为解释 AltPO 方法关系而新增的比较抓手。
- 方法之间的对比不能被简化为“拒答优劣”：标签语义、chosen/rejected 与 reference 的定义、retained loss、生成可读性和目标数据泄露都要分别检查。
- 第25册若把固定答复接入客服任务，应把它标为本项目的 IdkPO 风格适配，并检查过度拒答；不能宣称复现论文的完整方法或指标。

## SISA：在训练前限制一个样本影响到的模型范围

SISA 是 Sharded, Isolated, Sliced, Aggregated 的缩写。方法先将训练集划分为互不重叠的 shards，各自独立训练 constituent model；每个 shard 再切成 slices，按次序增量训练并保存 slice 边界状态。删除请求到达后，只重训包含目标样本的 shard，并从目标 slice 之前保存的状态开始重放之后的数据。推理时聚合各 shard 模型预测。

- Bourtoule et al., [*Machine Unlearning*](https://arxiv.org/abs/1912.03817)，IEEE S&P 2021。
- 核验位置：§IV（sharding、isolation、slicing、prediction aggregation）、§V（重训成本分析）、§VII（实验和效用/速度取舍）、§VIII（请求分布先验）。
- §IV 对切片计算成本的推导假设：不切片时每个 shard 训练 $e_0$ epochs；有 $R$ 个 slice 时，第 $r$ 个 slice 用前 $r$ 个 slice 的累计数据，令每个 slice 耗时相同，可得切片流程的总 epochs $e=2R/(R+1)e_0$，也就是每片的 epoch 数为 $2e_0/(R+1)$。第25册 runner 将其换算成随机 sample draws，属于可审计的本地训练协议近似；不是原论文逐样本 batch/shuffle 实现。
- 原论文在 Purchase、SVHN、ImageNet 等分类任务上报告速度与准确率取舍；例如，更多 shards 可以减少单次请求需要重训的数据量，但每个模型获得的数据更少，复杂任务上的效用可能下降。slice 检查点以额外存储换取回滚重训成本。
- 这些实验不是 LLM、LoRA 或自回归文本实验。论文不支持“共享同一通用 LM 基座、每 shard 只保存一个 adapter、再做 token 级概率聚合”必然保持其性质；若在第25册尝试这类小型改造，需标成 SISA-style adaptation 并单独测量。
- 第25册静态 runner 另在每个 slice 重新创建 AdamW，只持久化 LoRA adapter 权重，不保存 optimizer moments；每条删除请求报告 sample draws、旧状态处置路径、adapter 存储与 serving model 数。这些是项目实现选择，不是论文规定的唯一配置。目标数据仍需人工审核，runner 尚未执行，因此没有项目效果或时间结论。

## PEFT 多 adapter API 静态核对

`requirements-unlearning.txt` 固定 `peft==0.22.0`。对应的[PEFT 0.22.0 官方 `PeftModel` API](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model)确认 `PeftModel.from_pretrained` 和 `load_adapter` 均支持独立 `adapter_name` 与 `is_trainable` 参数；新加载的 adapter 默认不自动激活，需要通过 `set_adapter()` 选择。这与 SISA runner 的读取多个 shard adapters 并逐个切换方式相符。该文档核对只说明 API 参数契约一致，不代表本项目特定模型、硬件和环境已经通过运行验证。

## 与 NPO 的关系和证据边界

NPO 通过当前模型与固定参考模型对 forget answer 的 sequence probability ratio 构造负向偏好目标，并可配 retain loss。它与 AltPO/IdkPO 的关键差别是：NPO 的 forget prompt 没有 chosen alternate；IdkPO 提供固定的通用正向答复；AltPO 提供与 forget prompt 同域、具体相关的正向替代答复。

- Zhang et al., [*Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning*](https://arxiv.org/abs/2404.05868)。
- 上述区分是对论文目标和样本结构的概括，不推出任何方法在本项目一定更好。
- 把 SISA 与 GA/NPO/IdkPO/AltPO 放在一起比较时，应区分“训练前数据/检查点组织”与“训练后的权重更新目标”，其资源计数、适用时间点和效用基线不同。
