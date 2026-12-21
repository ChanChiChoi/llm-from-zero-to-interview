# 第二十五册第22章：离线蒸馏证据记录（2026-12-10）

## 范围

整理教师软目标、语言模型离线/在线蒸馏、拒绝采样蒸馏和项目拟用师生模型的 primary-source evidence。此处方法结论来自原论文/正式会议论文或模型官方仓库；本地数据合同、mask、评估和命令是针对当前客服流程建议项目的工程设计，不是引用论文验证过的最佳配置。

## 来源与可支持结论

| 来源 | 核验内容 | 可支持的写作结论 | 适用边界 |
| --- | --- | --- | --- |
| Hinton, Vinyals, Dean, [“Distilling the Knowledge in a Neural Network”](https://arxiv.org/abs/1503.02531) (2015) | 论文提出将大型模型/ensemble 的预测分布作为 soft targets，以较小模型完成 model compression；讨论温度化 softmax，实验包括 MNIST 与声学建模。 | 蒸馏可以传递教师分布而非仅传递单个硬类别；模型压缩是经典动机之一。 | 不是当前自回归指令模型、客服任务或 3B→0.5B 的配方；不能据此断言 logits KD 会胜过人审 SFT，也不能照搬原始实验配置。 |
| Agarwal et al., ICLR, [“On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes”](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf) 与[正式摘要页](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html) | 论文指出固定 teacher outputs / sequences 与学生推理时自采样序列存在 distribution mismatch；GKD 在 student-generated sequences 上用 teacher feedback，并研究 forward KL、reverse KL/JSD 等目标。 | 离线序列蒸馏可能遇到 teacher-forced 与学生实际生成状态不匹配；on-policy GKD 是不同的训练分支和问题定义。 | 论文实验采用 T5 任务与特定数据/算力，不能外推为 Qwen 客服任务上的收益。第22章使用它解释章节边界，第23章才做 on-policy 工程。 |
| Touvron et al., [“Llama 2: Open Foundation and Fine-Tuned Chat Models”](https://arxiv.org/abs/2307.09288), `3.2.3 | 报告介绍对 prompt 采样多条回复、用 reward model 打分选出答案，并将 rejection-sampled data 用于较小模型微调；报告也讨论迭代过程里的能力遗忘。 | teacher rejection-SFT 是公开模型开发报告中实际使用过的数据路线；K 候选选择仍依赖 scorer 和审核质量。 | 这是 Llama 2 私有数据、模型、reward model 与流程的报告，不公开本项目可复用的内部实现；其效果和参数不证明客服场景有效。 |
| Qwen, [Qwen2.5-3B-Instruct 固定仓库 revision `aa8e725...`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) | 固定仓库快照列有 config、tokenizer、tokenizer config 与模型权重文件。 | 本项目可以固定该 revision 作为 3B 教师候选。 | 文件存在不表示当前容器已下载、可运行或与 student tokenizer 完全兼容。 |
| Qwen, [Qwen2.5-0.5B-Instruct 固定仓库 revision `eaa56b...`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2) | 固定仓库快照列有 config、tokenizer、tokenizer config 与模型权重文件。 | 本项目可以固定该 revision 作为 0.5B student 候选。 | 同系列仓库都提供 tokenizer 文件，不足以证明 vocab token-to-ID、tokenizer backend 和 chat template 相同；本地训练器必须 runtime compare。 |
| Hugging Face PEFT, [LoRA configuration reference](https://huggingface.co/docs/peft/en/package_reference/lora) | `LoraConfig.target_modules` 可以使用 `"all-linear"`，或传入模块名列表；文档说明其包含模型线性层，特定 wrapper 有输出层例外。 | 项目 LoRA runner 可把 `all-linear` 与 `q_proj/v_proj` 作为显式对照入口。 | 文档页面是当前官方文档，项目实际锁定 `peft==0.22.0`；目标版本的接口和模块名仍须目标容器核验。此处不声称 all-linear 对本任务更优。 |

## 项目目标与损失口径

- **Response/sequence KD：** 教师只看已批准 train prompt，不看该行人工 assistant target；生成候选经逐条合同审核后，最终 approved target 才进入 train。Dev/holdout 继续使用原始人工目标。序列蒸馏可由同一 SFT trainer 消费，但必须以来源字段与 run manifest 区分普通人工 SFT。
- **Offline logits KD：** 教师与学生读取相同 token ID 序列；assistant-only label mask 与 causal next-token shift 对齐。首版混合目标为 `alpha*T^2*KL(pT^T || pS^T)+(1-alpha)*CE(y_human,pS)`。这是一项待实测的工程起点，`T=2, alpha=0.9` 不代表公认最优值。
- **Compatibility gate：** 比较整个 token-to-ID map、fast tokenizer backend serialization、chat template、special-token map、assistant end ID 和 train/dev 每行实际 token IDs；模型 config 的输出 vocab 维度需相等并覆盖最大 token ID。两个固定 Qwen 官方 config 都报告 `vocab_size=151936`，但 config 宽度不等同于 tokenizer map 条目数；训练器按 `get_vocab()` 构造有效 token ID mask，并在 softmax 前将未映射输出列屏蔽。实际 tokenizer 映射及未映射列数要在目标 revision runtime preflight 后报告。任何映射/模板/输出维度不一致都让 full-vocabulary KD preflight fail。
- **Resource gate：** preflight 报告单个 FP32 logits tensor 的理论字节数 `B×S×V×4` 作为下界，不冒充峰值显存。峰值要由目标硬件真实 run report 记录；若超限再缩 batch/sequence 或替换教师，同时保留每次配置和失败证据。
- **Behavior gate：** KL、hard CE 和 teacher match 是训练诊断，不是安全/任务通过率。各方法用同一开发集人工盲评、错误家族、过度拒绝、未知处理、跨语言和通用回归对照；冻结选择后才用 holdout。

## 本地实现边界

`generate_best_of_n_candidates.py` 支持 `--candidate-role teacher`，只对已批准 train prompts 开放，并记录教师 role/model/revision；第18章 candidate scoring/approval/rejection-SFT lineage 保留该字段。`prepare_teacher_distillation.py` 将单/多 teacher candidate 和 review file hash 绑定，只有显式批准目标可导出到新 response-SFT manifest。`train_offline_logit_distillation.py` 用 pinned teacher/student、preflight tokenizer 比较、assistant mask 与可配置 LoRA/full update 实现离线全词表 KL。

上述本地脚本与第22章当前目录为代码交付，不构成实际生成、tokenizer 兼容、模型接口、显存、loss 收敛或客服效果证据。目标 response 数据仍待审核，尚无模型下载、GPU/训练、teacher pool、run report 或盲评结果；这些结论要等用户目标容器运行后补写。
