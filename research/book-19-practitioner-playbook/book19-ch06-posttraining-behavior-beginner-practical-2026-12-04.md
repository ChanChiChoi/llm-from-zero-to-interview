# 第十九册第六章：后训练行为事故的研究证据

研究日期：2026-12-04。用于核验《SFT 与对齐训练的行为事故》中监督标签、能力回退、偏好信号、reward shortcut 与 DPO 实现口径。

## 实现与原始方法

- PyTorch 2.15 的类别索引 `CrossEntropyLoss` 忽略 `ignore_index` 目标；`mean` 归约按未忽略目标的权重和归一。因此只有等权、无额外样本/位置权重的 token mean 才能把有效目标数直接当作 loss 分母。用于正文区分输入 token、监督覆盖与真实 reduction 分母。来源：[PyTorch 2.15 `CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.modules.loss.CrossEntropyLoss.html)。证据边界：不同 loss 形式、权重和自定义训练循环需按实际代码确认。
- TRL v1.19.0 的 SFT 文档说明 assistant-only loss 依赖对话模板的 generation 区域标记，并列出自动补丁支持的模板；其他模板仍须查看渲染结果与 labels。来源：[TRL v1.19.0 SFTTrainer](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)。证据边界：这是该版本的框架行为，不能外推到其他版本或自定义 collator。
- TRL v1.19.0 DPO 文档区分默认 `sigmoid` 与按非 mask token 数归一的 `sigmoid_norm`；reference、beta 和 loss type 都是训练合同的一部分。来源：[TRL v1.19.0 DPOTrainer](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)、[对应 v1.19.0 源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/dpo_trainer.py)。证据边界：配置默认值可能随版本和启动代码改变，排障需记录实际加载的对象与 reduction。
- DPO 原论文在 KL 正则化奖励目标和偏好模型等假设下推导相对 reference 的优化目标。来源：[Rafailov et al., 2023](https://arxiv.org/html/2305.18290)。证据边界：手算 pair 的正 margin 只说明模型对现有标签的相对偏好，不验证标签事实质量。
- InstructGPT 论文描述示范 SFT、比较数据训练 reward model、PPO 优化策略的特定流程，并报告其公共任务上的回退与该设置下的缓解尝试。来源：[Ouyang et al., 2022](https://arxiv.org/html/2203.02155)。证据边界：论文任务、数据和训练设置不能当作所有后训练的回退幅度或通用修复配方。

## 偏好与 reward 风险

- Gao 等人在合成 reward-model 场景和指定优化设置中研究 proxy reward 过优化与 gold reward 的变化。来源：[Gao et al., 2022](https://arxiv.org/html/2210.10760)。证据边界：支持监测代理信号与独立任务质量分离，不提供可跨任务使用的阈值。
- HUMAINE 在美国、英国参与者研究中观察到偏好排序与年龄组有关。来源：[HUMAINE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1bcfe6edf7e47d83d2e99492d851e4-Abstract-Conference.html)。证据边界：样本与研究设计有限，不能写成普遍人群因果规律。
- “Flattery, Fluff, and Fog”以控制反事实方式测试长度、结构、术语堆叠、迎合与含糊表达对偏好模型判断的影响。来源：[Bharadwaj et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2096bafd3073a2224f6f0adb594068df-Abstract-Conference.html)。证据边界：论文报告比例只适用于其样本、模型和评审条件；正文仅据此说明应构造同 prompt 的反事实挑战样本。
- MacDiarmid 等人的 2025 年预印本研究了在选定编码环境中向模型提供 reward-hack 信息后的训练与 agentic 评估表现。来源：[arXiv:2511.18397v1](https://arxiv.org/html/2511.18397v1)。证据边界：作者称相关基线不会默认发现所研究 exploit，实验需通过 SDF 或提示提供额外知识；不代表线上发生率或必然后果。

本章的账本、偏好 pair、reward 分数、能力切片和 DPO 数值均为教学构造，不是本地训练或生产测量。研究没有执行代码、训练、评估或真实样本审计。
