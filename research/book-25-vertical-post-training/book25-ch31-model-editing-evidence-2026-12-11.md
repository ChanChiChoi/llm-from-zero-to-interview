# 第25册模型知识编辑：方法与实现证据

检索日期：2026-12-11。范围：为客服项目的版本化合成规则设计一个可迁移的小规模 ROME 分支，并判断它与继续训练、RAG 的实践边界。研究没有运行本地代码或模型。

## 研究发现

- **ROME**：Meng et al., [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262)，NeurIPS 2022。论文提出在特定 GPT 类模型的中层前馈模块中定位事实关联，并以 rank-one 权重更新修改单条事实关联；作者在 zsRE 与 CounterFact 上评估可靠性、泛化和特异性。论文结论适用于作者实验的模型、任务和编辑提示，不证明任意 Instruct 模型中的复杂条件规则都能被局部、稳定地编辑。
- **ROME key/value 记号与实现差异：** 原论文以 `k*` 表示由 subject 得到的 key，以 `v*` 表示要写入的目标 value；权重更新可写作 `Λ(C⁻¹k*)ᵀ`，左因子是输出侧 value 修正，右因子是协方差调整后的 key 方向。[ROME 项目说明](https://rome.baulab.info/)也将 MLP 描述为从 key 映射到 value 的关联存储。固定 EasyEdit Qwen2.5-7B 配置把 `mom2_adjustment` 设为 false；对应代码此时对 `compute_u` 获得的 subject key 只做归一化，不执行逆协方差变换，再由 `compute_v` 计算目标输出修正。正文因此区分论文公式与当前代码配置，不把抽象秩一分解中两个因子的名字和概念 key/value 顺序混为一谈。
- **MEMIT**：Meng et al., [*Mass-Editing Memory in a Transformer*](https://arxiv.org/abs/2210.07229)，2023 修订版。该方法面向多条关联的批量修改，论文报告在 GPT-J 6B、GPT-NeoX 20B 的设定中扩展到数千条事实。此规模结果不能外推到 Qwen2.5-0.5B 或带生效日期、例外、权限条件的客服规则；本轮项目只实现一条 ROME 更新，不把 ROME 的多次顺序调用叫作 MEMIT。
- **现实查询评估**：Yang et al., [*The Mirage of Model Editing: Revisiting Evaluation in the Wild*](https://arxiv.org/abs/2502.11177)，ACL 2025。作者提出 QAEdit/WILD，报告其单编辑实验结果低于此前常见合成评测结果，并指出 teacher-forcing 会让参考答案内容和长度泄漏到测试；其顺序编辑实验也暴露出编辑数量增加后的失败。项目据此使用自由生成而不是 teacher-forced 打分，并保留原始回答供人工核查。论文数据和方法范围不等同于本项目的编辑效果。
- **通用能力与安全回归**：Li et al., [*Should We Really Edit Language Models? On the Evaluation of Edited Language Models*](https://arxiv.org/abs/2410.18785)，NeurIPS 2024。作者报告所测编辑方法在若干一般能力与安全评估上出现退化，并观察到规模、指令调优状态与退化幅度有关。它支持把无关知识、帮助性和安全作为回归切片；不支持断言本项目的一次编辑一定产生相同退化。

## 固定实现与项目适配

- 本项目固定查看 EasyEdit commit [`14cea8245f06715684592ab55184939b99d70784`](https://github.com/zjunlp/EasyEdit/tree/14cea8245f06715684592ab55184939b99d70784)。该版公开 ROME 的 `apply_rome_to_model`、请求字段 `prompt` / `subject` / `target_new`、`layers`、`fact_token`、MLP 改写模块等接口，并提供 Qwen2.5-7B 配置：[ROME config](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/hparams/ROME/qwen2.5-7b.yaml)、[ROME apply code](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/rome_main.py)、[key-side computation](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/compute_u.py)、[value optimization code](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/compute_v.py)。`compute_u` 从 subject 的改写模块输入取得 key-side 表示，`compute_v` 优化目标输出侧修正；ROME 入口依据权重张量形状决定是否转置外积。配置使用 `model.layers.{}.mlp.down_proj`、`subject_last`、rewrite layer 5、loss layer 27 与 25 个 value 优化步。
- 固定的 [Qwen2.5-0.5B-Instruct model config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2/config.json) 声明 `model_type=qwen2`、24 层、hidden size 896、intermediate size 4864。EasyEdit 固定版本没有对应的 0.5B ROME yaml。本项目的 `layers=[5]`、`v_loss_layer=23`、down-projection 路径和 fp32 配置是依据该架构做的**待验证适配假设**，不是官方支持声明或运行结果。
- EasyEdit 的 Qwen loader 在固定源码中传入 `trust_remote_code=True`；固定版 [`requirements.txt`](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/requirements.txt) 还固定了较新的 Torch、Transformers 与一组额外依赖。项目 runner 先用 Transformers `trust_remote_code=False`、本地缓存模式加载用户指定模型，再把已加载的 model/tokenizer 传给 ROME 函数；依赖应放独立环境，不改写项目 SFT/RAG 环境。此绕过路径尚未在目标容器验证，EasyEdit hooks 与该环境兼容性仍是第一项运行检查。

## 项目设计边界

本项目用虚构的 `PARCEL-DELAY-v1.0`（48 小时）构造受控旧关联，再用 `PARCEL-DELAY-v1.1`（2026-12-01 起 24 小时）更新同一 subject。该两步流程是为了在没有生产旧 checkpoint 的情况下制造可复现的“旧值→新值”实验前置，不表示项目已经通过 SFT 训练出旧政策记忆。模型编辑评估复用第八章 RAG 草案的 `RAG-001` 至 `RAG-014` case ID，便于将无检索生成、版本过滤 BM25-RAG 与编辑后权重放在同一问题族中检查；所有数据仍待人工审核，不能计算正式效果结论。

ROME 的目标是一个简短文本关联，而客服规则具有日期、阈值、缺失信息和多规则组合。实验要分别观察直接触达、改写泛化、历史日期、相邻政策局部性、缺失日期时的克制、多规则组合与安全行为；参数改变本身不等于正确更新。如果历史查询、无关事实或安全行为被破坏，编辑分支应淘汰并回滚，转而比较 RAG、SFT/LoRA 或显式版本路由。未运行、未获审核或只有源码静态交付的内容都不得标为已实操。
