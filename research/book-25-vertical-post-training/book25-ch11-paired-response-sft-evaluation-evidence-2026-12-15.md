# 第11章：response SFT 全参与 LoRA 盲化比较的研究依据

- **检索日期：** 2026-12-15
- **问题：** 自然语言 response 没有唯一正确句子时，怎样在同一批客服场景上比较全参数 SFT 与 LoRA，同时核验训练/评估合同并保留人工行为判断？
- **范围：** 本项目固定的合成客服响应 dev split 和 `assistant_behavioral_response` rubric。外部研究用于借鉴匿名同题比较和识别判断偏差，不用于推断本项目效果或通用人类偏好。
- **检索：** Web 搜索关键词包括 `Chatbot Arena anonymous battles same question model identity disclosed after voting`、`pairwise LLM judge position bias swap answers` 和论文标题。优先核对原论文页面与正式会议论文索引。

## 来源与发现

### Zheng et al., “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”

- **来源：** Lianmin Zheng et al., 2023, NeurIPS Datasets and Benchmarks Track / arXiv:2306.05685。[arXiv 原文](https://arxiv.org/abs/2306.05685)，[NeurIPS 论文页](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)。
- **原文位置：** arXiv 页面第 53、66、73、80–84、112–115、128–135 行及第 3.3–3.4、4.1 节。
- **支持的判断：** 论文描述 Chatbot Arena 的匿名双模型对战：同一问题同时显示两个匿名模型回答，投票后再揭示模型身份。其研究分别使用专家/众包人类投票和 LLM judge，并明确记录 pairwise 判断可能受候选位置影响；对自动 LLM judge 交换答案顺序可检测/缓解位置偏差。研究也指出成对比较与单回答打分各有取舍，结果应结合评估任务解释。
- **不支持的判断：** 论文不能证明本项目的 response rubric、合成样本、两模型小样本结果具有相同的人类一致率或代表性，也不能证明一次随机化足以消除任何人工判断偏差。论文中 LLM judge 的位置效应数据不应直接冒充人工 reviewer 的偏差测量。

### Chiang et al., “Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference”

- **来源：** Wei-Lin Chiang et al., 2024, arXiv:2403.04132。[arXiv 原文](https://arxiv.org/abs/2403.04132)。
- **原文位置：** 摘要及第 4–5 行。
- **支持的判断：** 论文报告其平台中的众包问题具有一定多样性和区分度，并分析人类投票与专家评分的一致情况；这是平台及其采样机制下的证据，支持把人类偏好作为开放式回答评估的一类证据来源。
- **不支持的判断：** 不支持把大规模平台投票的统计性质迁移到本项目最多数个 challenge family 的小型合成 dev 集，也不提供本项目的置信区间或晋级阈值。

### Hugging Face Transformers v5.27.0 `TrainingArguments`

- **来源：** Hugging Face Transformers v5.27.0 [Trainer / `TrainingArguments` 官方文档](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer)。
- **原文位置：** TrainingArguments 参数签名及优化器、scheduler、warmup、Adam beta/epsilon、weight decay、gradient accumulation、max grad norm 与精度参数说明。
- **支持的判断：** 固定版本的 API 明确暴露 `lr_scheduler_type`、`lr_scheduler_kwargs`、`warmup_steps`、`optim`、`optim_args`、`weight_decay`、`adam_beta1`、`adam_beta2`、`adam_epsilon` 和 `max_grad_norm` 等训练参数。optimizer 默认可能随 PyTorch 版本而变；本项目因此显式选 `adamw_torch`，并把关键值写进 run report，供 full/LoRA 受控比较复核。
- **不支持的判断：** 文档签名不证明本项目容器安装组合可运行，也不证明该配置训练质量、速度、稳定性或方法优劣；这些仍需目标容器运行与实际评估。

## 对本项目的落点

- response SFT 的全参数与 LoRA 路线应使用同一 `assistant_behavioral_response` manifest、训练样本选择、dev 输入、tokenizer、mask、序列长度与解码设置；代码比较器先检查这些合同、工件 hash 和预测覆盖，再生成质量盲评包。
- 同一 dev 输入展示两个候选回答，候选 A/B 顺序按样本随机化；reviewer 只看输入、 rubric 维度和匿名回答。每个回答分别按 rubric 打分并标记关键失败，同时记录整体偏好/平局/两者均不可接受。模型身份、family 与 A/B 映射留在私有文件，审核完成后才用于配对分析。
- 训练/运行成本和协议匹配是工程比较；rubric 分数、关键失败及偏好票是行为证据。比较工具不自动选择 winner，不把小样本均值写成安全或生产结论。现有 dev split 样本量较小，输出只用于流程演练和发现错误；holdout 仅在配置/模型选择冻结后运行一次。

## 证据等级与保留问题

- 来源属于原始研究论文与平台方法说明；所述方法和结果限于其公开论文及数据条件。
- 本地的“同题双候选、匿名到投票后、随机 A/B、rubric 维度评分”是为当前项目设计的受控评估流程，不是对 Chatbot Arena 的复刻，也尚未通过目标容器或 reviewer 实验验证。
- 待实际双人评分后检查：评分分歧、关键失败漏报、随机 A/B 位置分布、样本/family 覆盖，以及是否需要扩大 challenge dev 集。若两条 SFT 分支无法对齐训练/评估合同，比较脚本应拒绝生成受控比较包，先修正实验条件。
