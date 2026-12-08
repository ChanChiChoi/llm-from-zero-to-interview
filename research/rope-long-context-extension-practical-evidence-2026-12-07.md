# RoPE 长上下文扩展的工程证据与边界（2026-12-07）

## 本章采用的事实

- **Position Interpolation（PI）**：原论文报告在 RoPE 模型上把 LLaMA 7B–65B 的上下文从 2K 扩展到最高 32K；摘要称微调最多 1,000 步。其方法按比例压缩位置坐标，并非只改服务输入上限。结果限定于论文模型、数据和评测。
  - 来源：[Chen et al., Extending Context Window of Large Language Models via Position Interpolation](https://arxiv.org/html/2306.15595)
- **YaRN**：论文将 YaRN 定义为 NTK-by-parts 位置插值与 attention scaling 的组合。论文比较包含 LLaMA 7B 的滑窗困惑度实验；作者报告其方案在指定设置中用较少训练步数取得与 PI 相近的结果。正文保留定性结论，不推广为所有模型通用的效率倍率。
  - 来源：[Peng et al., YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/html/2309.00071)
- **LongRoPE**：论文提出搜索非均匀位置插值因子；2M 窗口结果采用渐进流程，先将模型微调到 256K，再做第二次位置插值扩展至 2,048K，并对 8K 长度重新调整以恢复短上下文表现。不能将该数值理解为改一个配置即可得到的通用能力。
  - 来源：[Ding et al., LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/html/2402.13753)
- **Llama 3 405B 长上下文训练**：技术报告记载 RoPE base frequency 为 500,000；405B 模型从原始 8K 逐步经六阶段扩至 128K，该长上下文预训练阶段约使用 800B tokens。报告以短上下文评测恢复和 needle-in-a-haystack 测试检查适配。这些细节只适用于报告所述训练。
  - 来源：[Dubey et al., The Llama 3 Herd of Models](https://arxiv.org/html/2407.21783)
- **位置鲁棒性训练**：ICML 2026 的 Shuffle the Context 通过扰动 RoPE 索引生成位置不同的序列视图，并用自蒸馏提高视图间预测一致性；摘要报告实验模型为 Llama 3 8B、Qwen 3 4B。正文仅用它说明训练也可针对证据位置敏感性，不外推成通用提升。
  - 来源：[Li et al., Shuffle the Context: RoPE-Perturbed Self-Distillation for Long-Context Adaptation](https://proceedings.mlr.press/v306/li26cs.html)

## 教学与评测取舍

本章将“服务可接收长度、训练序列长度、位置映射、任务有效上下文”分开；用合同条款漏检引出排查，随后介绍坐标压缩、按频率缩放、长上下文继续训练，最后落到固定 checkpoint/tokenizer/推理配置后测试证据位置、干扰、短上下文回归和服务资源。该评测建议属于工程方案，不是以上论文统一采用的基准协议。
