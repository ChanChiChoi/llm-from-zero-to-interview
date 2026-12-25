# 第23章 on-policy GKD 与多教师路由证据（2026-12-10）

## 范围

核对固定回答蒸馏与 student on-policy GKD 的工程差别、可比较的 divergence，以及多教师路由与逐样本教师资格判定的差别。该记录支撑第23章当前实操选择，不是本项目模型效果或容器兼容性结论。

## 方法证据

- Generalized Knowledge Distillation（GKD）在学生自生成输出序列上取得教师 logits 反馈，并把 supervised/off-policy 与 on-policy data fraction 作为可比较设置；论文讨论 forward KL、reverse KL 和 JSD，强调 divergence 与采样设置的任务依赖性。[ICLR 2024 原始论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf) 支持本章把固定示范和学生 rollout 分成独立分支，并用三种 divergence 做候选比较；它不证明本项目客服任务收益，也不指定本项目的采样温度。
- Hugging Face 当前 GKDTrainer 文档暴露温度、`lmbda`、`beta`、`max_new_tokens`、teacher model 和 `loss_type` 等设置，说明现成 trainer 也提供多项需要锁定的实现决策。[官方 GKDTrainer 文档](https://huggingface.co/docs/trl/gkd_trainer) 文档是动态 API 页面，且本项目本轮未安装或运行 TRL；因此先用自定义的最小 PyTorch loop 固定 rollout、tokenizer 和 route 记录，不把文档参数写成本地运行证据。
- MT-SDPO 研究把 domain-routed multi-teacher 作为对照，再通过私有答案 verifier 判断每个教师在每条样本上的资格；其系统还包括多 rollout、成功轨迹自锚点、sanitizer 和 EMA self-teacher。作者在特定多学科数据、模型和 verifier 设置中报告了逐样本教师选择带来的能力整合结果，同时指出若教师池没有任何正确教师，verifier 分配也无法创造覆盖。[MT-SDPO 原始预印本](https://arxiv.org/abs/2609.02548) 这支持区分“按挑战族选教师”与“按样本独立验证教师答案”，不支持把本章简化路由脚本称为 MT-SDPO，也不外推其效果到客服行为。

## 工程采纳与边界

- 本章实现每个 optimizer update 前由当前 student 重新生成 completion，在学生实际生成的 token 前缀上计算教师/学生全词表分布差；离散生成本身不反向传播。训练仅读取 human-approved synthetic train prompt，不把审核 target 泄漏到 rollout。
- full-vocabulary 训练要求 teacher/student tokenizer 映射、backend、chat template、special tokens 和模型输出维度兼容。当前不支持把异词表 logits 按列号强行比较；此时应选择兼容 teacher，或走第22章 text/sequence KD。
- 多教师实现只做 `challenge_family_id` 路由，支持不同模型或同基座不同训练 adapter；逐次只在设备驻留一个 teacher，以控制常驻显存。其 teacher reload 成本、路由偏差和负迁移必须实测。相同 model/revision 的 prompt variants 被视作一个权重身份。
- 本轮未载入 tokenizer/权重、未跑 preflight、未生成 rollout、未训练、未做 verifier/人审仲裁、未测 GPU、速度或行为。模型本地运行状态、显存、loss 和效果均未知。

## 2026-12-15：生成 token 归一化与 CUDA 运行门

| 来源 | 核验内容 | 可支持的工程结论 | 适用边界 |
| --- | --- | --- | --- |
| Tan et al., [“On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes”](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf) | ICLR 2024 论文算法在每个训练步骤从学生策略采样输出，再用教师 token 分布提供反馈；式(4)说明不对学生抽样分布反传梯度。 | 当前学生生成的前缀是 on-policy 监督状态；对 completion token mask 做明确损失聚合，并记录学生采样与教师反馈。 | 论文目标写作样本/轨迹期望；不规定本项目自定义 PyTorch loop 的 gradient accumulation 分母实现，也不保证客服任务效果。 |
| Hugging Face TRL, [GKDTrainer 源码](https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py) 与 [PR #7925](https://github.com/huggingface/trl/pull/7925) | 当前源码按 completion mask 选取 JSD token 项；PR 于 2026-11-03 合并，修复 on-policy/sequence-KD 分支继续用被替换参考答案 token 数作为 `num_items_in_batch` 分母的问题，改为在生成后统计实际 completion token。 | 本地实现把每条 rollout 的 token-mean loss 乘实际 completion token 数累积梯度，并在 clip/optimizer step 前除以该 update 的实际 token 总数；从而使不同长度 rollout 的 token 权重与章节公式一致。 | TRL `main` 是滚动源码，本项目 requirements 没有 TRL，也未采用 GKDTrainer；PR 说明特定框架分支的问题与修复，不是本地运行或本项目方法收益证据。 |

本项目采用的 reduction 选择是对当前 optimizer update 内所有有效 completion token 取平均；当 `gradient_accumulation_steps=1` 时，逐条 token mean 与整个窗口 token mean 相同。累积多条长度不同的 rollout 时，若把每条 mean loss 简单除以累积步数，优化目标会变成每条回答等权，和本项目公式不符。CUDA 运行门与运行时报告是项目可靠性控制，不由上述论文或 TRL 源码替本地容器作兼容性证明；训练需用户侧报告确认。
