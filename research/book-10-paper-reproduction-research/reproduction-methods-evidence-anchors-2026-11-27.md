# 实验复现方法的研究锚点与证据边界（2026-11-27）

本记录保存第十册第四章本轮核对的公开来源事实及其适用范围。教学算例不在此作为研究结果记录。

## NeurIPS 2026 的复现与投稿指引

- NeurIPS Paper Checklist 对各条目允许回答 yes、no 或 n/a，并允许给出理由；其目标是促进严谨性、透明度和可复查性，不是把回答压成论文质量总分。代码公开也不是所有贡献类型的统一强制条件；应阅读对应会期和 track 的具体政策。[Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- NeurIPS Code and Data Submission Guidelines 鼓励对依赖实验结果的主要贡献提供产出该结果的代码，并鼓励提交新数据集；代码应尽量自包含、可执行，若受专用硬件或非开放依赖限制，应说明原因。数据指南还建议提供长期可访问仓库、持久标识、元数据标准和许可/访问限制。[Code and Data Submission Guidelines](https://neurips.cc/public/guides/CodeSubmissionPolicy)
- NeurIPS 2026 MLRC Call for Reproducibility 接纳对既有结果的确认、部分复现、未复现、泛化、meta-reproducibility、研究工具及自动化复现等工作。它只定义该会期 track 的征稿范围；不能据此把单次运行失败自动分类为有效负结果。[Call for Reproducibility](https://neurips.cc/Conferences/2026/CallForReproducibility)

## 随机性与确定性

- PyTorch 2.15 Reproducibility 文档说明，跨 PyTorch release、单独提交版本、平台以及 CPU/GPU 执行都不保证完全相同；相同 seed 只是控制随机来源的一部分。文档还明确指出，确定性操作常比非确定性操作慢，可能降低单次性能。[PyTorch 2.15 Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- 同一文档说明 `scaled_dot_product_attention` 会在运行时分派到不同后端；不同后端在相同输入和 dtype 下也不保证逐 bit 一致。文档对各 backend 的前向与反向确定性分别说明：FlashAttention 后端的反向默认包含非确定性原子操作，严格确定性配置可启用不同反向实现。该行为是 PyTorch 2.15 的具体实现说明，不能不加核对地外推到其他版本、设备或自定义 kernel。[PyTorch 2.15 Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## pass@k 估计

- Codex 论文对每题采样 n 个候选、其中 c 个通过测试、评估 k 个候选的 pass@k 给出估计 `1 - C(n-c,k)/C(n,k)`，并将其作为无偏估计；直接用 `1-(1-pass@1)^k` 替代会产生偏差。论文的估计依赖已采样候选池和功能测试协议，HumanEval 分数还绑定其题目、采样温度、候选数和沙箱。[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374v2)

## 数据与训练记录工具入口

- DVC Get Started 文档以小型 metadata 文件记录数据对象并将该 metadata 与 Git 版本管理；实际数据文件放入 cache/远端存储。该流程可帮助追踪数据快照，但不自动解决数据许可、可访问性、分布差异或评估污染问题。[DVC Get Started](https://dvc.org/doc/start)
- Hugging Face Transformers Trainer 文档说明 Trainer 管理 batch、shuffle、padding、前向计算、loss、反向传播和权重更新，并通过 TrainingArguments 配置 batch、训练时长和分布式策略。它是当前文档入口，实际复现仍应记录使用的库版本、参数和自定义流程。[Trainer](https://huggingface.co/docs/transformers/main/en/trainer)
- Pineau 等人的 NeurIPS 2019 Reproducibility Program 总结将 reproducibility 描述为在相同代码与数据（可得时）下取得相似结果；该论文讨论的是其 NeurIPS 2019 计划，不构成所有研究社群的统一术语定义。[JMLR 2021 report](https://jmlr.org/papers/v22/20-303.html)

## 本章教学数值的范围

准确率、seed 统计、资源账本、pass@k 5 候选手算、RAG 支持率和 FlashAttention 性能/内存数字中，正文明确标为构造输入或原论文特定实验值。构造值只演示算术、记录方法或错误诊断，不表示当前设备、数据集、模型或服务的实测收益。
