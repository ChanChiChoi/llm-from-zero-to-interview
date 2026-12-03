# Self-Consistency 与采样：方法与边界证据

检索日期：2026-12-03

## Self-Consistency 原始实验

- 来源：Wang et al., [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171v4)，ICLR 2023。
- 来源支持：方法从同一问题采样多条推理路径，再按最终答案聚合；原文报告 UL2、GPT-3、LaMDA、PaLM 在指定算术与常识基准上的结果。主要实验每题采样 40 个输出，每种设置重复 10 次；论文报告采样数增加时指定实验中的表现改善。
- 证据等级：source-backed（原始论文实验）。
- 适用边界：结论绑定论文中的模型、任务、提示、参数和答案解析协议。它不证明任意模型、任意业务或任意增大的候选数都会变好，也不说明候选相互独立。

## pass@k 与候选池命中

- 来源：Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/html/2107.03374v2)，NeurIPS 2021。
- 来源支持：HumanEval 论文在每题生成 n 个样本并统计其中 c 个通过测试的候选后，以 `1 - C(n-c,k)/C(n,k)` 估计随机无放回抽 k 个至少命中一个通过样本的概率；论文指出直接用经验 pass@1 推算 `1-(1-p)^k` 会有偏差。
- 证据等级：source-backed（原始论文及评估协议）。
- 适用边界：pass@k 描述候选集合覆盖或 oracle 可选空间；它不说明实际系统有没有 parser、测试器或 verifier 找到正确候选。测试集覆盖仍决定“通过”能说明什么。

## 采样参数的接口合同

- 来源：Hugging Face [Transformers Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)，访问日期 2026-12-03。
- 来源支持：文档将 greedy 与 multinomial sampling 作为不同生成路径，sampling 需要 `do_sample=True`；temperature、top-k、top-p、min-p、top-h、typical-p、epsilon/eta 等是不同的生成控制项。模型 `generation_config`、框架版本和运行时会影响默认值与参数行为。
- 证据等级：source-backed（官方接口文档）。
- 适用边界：此接口描述只适用于 Transformers，不代表所有托管 API；重复实验要保存模型、tokenizer、完整有效参数、停止规则、批处理及随机种子。

## Nucleus sampling 与 Min-p 证据分歧

- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751v2)，ICLR 2020：提出 nucleus/top-p sampling，并在指定 GPT-2/WebText 长文本生成设置中评估多样性与文本质量。该证据不等于对数学或代码推理正确率的保证。
- Nguyen et al., [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082v8)，ICLR 2025：报告 min-p 在其若干基准、高温度及人类评价设置中的收益。
- Schaeffer et al., [Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models](https://arxiv.org/abs/2506.13681v2)，2025：对原论文的人类评价与 benchmark 证据复核后，对 min-p 的普遍优势提出不同结论。
- 证据等级：source-backed（方法论文及后续证据复核）。
- 适用边界：不同工作对任务、超参数搜索、实现和评价协议的控制不同；本章因此把 min-p 作为可比较配置，不称为默认优选方案。

## 2026 年多数投票回退证据

- 来源：Bahuguna, [When Self-Consistency Backfires: Majority Vote Hurts the Majority of Hard Science Problems for Small LLMs](https://arxiv.org/abs/2608.11403v3)，arXiv 预印本，修订日期 2026-10-21。
- 来源支持：论文在 198 道 GPQA Diamond 题上测试 Qwen2.5-7B 与 Llama-3-8B，报告 64 条候选的多数投票使单题准确率在 56.6% 与 65.7% 的题目上下降；总体准确率则分别从 0.342 到 0.369、从 0.273 到 0.313，说明平均值可能掩盖单题回退。论文还指出仅凭低熵或投票一致度门槛未能在其协议中解决问题。
- 证据等级：source-backed（单篇预印本的实验结果）。
- 适用边界：预印本、模型与基准范围有限，且文中公开了多次更正和实验边界。它支持按问题与领域分层验收及谨慎使用无 verifier 早停，不支持“Self-Consistency 通常有害”或对其他模型的因果结论。

