# 小模型、边缘 Transformer 与设备 profile 证据

- 核验日期：2026-12-07
- 用途：支撑第二十三章对小模型结构、数据、设备存储路径和端侧实测的改写。
- 证据范围：论文的能力与速度数据只支持其模型、任务、数据、设备、量化和 runtime；Gemma 文档支撑其公开架构/部署机制，不替代目标设备 profile。

## 小模型结构与训练证据

| 来源 | 核验事实 | 边界 |
| --- | --- | --- |
| [MobileLLM (ICML 2024)](https://proceedings.mlr.press/v235/liu24ce.html)；[论文 PDF §3.6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24ce/liu24ce.pdf) | 论文研究亚十亿参数的深而窄结构、嵌入共享、GQA 和相邻 block 权重共享；在 iPhone 13 / iOS 17.2.1 / ExecuTorch MPS 上测量 MobileLLM-125M 与 MobileLLM-LS-125M FP16。对照中，双倍层数并共享权重的变体执行时间比 MobileLLM 高 2.6%；双倍层数但不共享权重的对照高 86% | 固定模型与 iPhone 软件设置，不能推广为所有 block-sharing 或手机架构的速度定律 |
| [OpenELM](https://arxiv.org/html/2404.14619v2) | 逐层调整 attention heads 和 FFN multiplier，越靠近输出层逐步增加维度；Apple Silicon 结果使用 M2 Max、64GiB RAM、macOS 14.4.1、MLX 0.10.0 和 8-token lazy evaluation | 论文的结构消融和 Apple Silicon profile 属于其训练与实现，不证明所有非均匀宽度分配更优 |
| [SmolLM2](https://arxiv.org/html/2502.02737v1) | 分阶段调整预训练数据混合，并对高质量数学与代码数据等做评估/消融 | 数据配方影响论文模型能力；不构成端侧速度或通用数据配方结论 |

## 设备执行与成本证据

| 来源 | 核验事实 | 边界 |
| --- | --- | --- |
| [Gemma 3n 官方技术文档](https://ai.google.dev/gemma/docs/gemma-3n?hl=en) | PLE 数据可独立生成并保存在快速存储；文档说明 PLE 可放在闪存而不是运行时 VRAM。MatFormer 支持在大模型中选择较小嵌套模型，音频/视觉参数可按任务跳过 | 支持模型设计和目标架构机制的说明；具体内存峰值、加载延迟与端侧体验仍需在目标设备测量 |
| [MobileMoE (arXiv 预印本，v1)](https://arxiv.org/html/2605.27358v1) | 作者在 ExecuTorch 中实现自定义 MoE operator；在 Galaxy S25 与 iPhone 16 Pro 测量，batch size 1、INT4 权重和 INT8 动态激活。MobileMoE-S 与 Dense MobileLLM-Pro 权重约 0.68GB/0.55GB，14 项 benchmark 平均分约 44.0/45.5；作者报告 prefill 快 1.8–3.8 倍、decode 快 2.2–3.4 倍。作者还报告 Galaxy S25 上真实 prompt 的 MoE 峰值 RSS 可为 dummy prompt 的 1.2–2.1 倍 | 速度来自定制算子、论文指定模型/设备/精度和 prompt；真实 prompt 的 RSS 差异也只适用于作者的模型与输入集合。作为 arXiv 预印本，需标明作者报告，不写成普遍或已独立复现的端侧结论 |
| [Demystifying Small Language Models for Edge Deployment (ACL 2025)](https://aclanthology.org/2025.acl-long.718/) | 收集 68 个模型，覆盖至 Llama 3.2（2024-09）；用 10 个数据集评估能力，并在两块真实开发板上测 prefill、decode 与内存 | 适合作为能力和设备成本联合评测的组织案例；模型时间范围和两块设备不足以构成当前模型排行榜或普遍设备结论 |

## 本章采用的教学组织推断

1. 用“离线手册助手”把模型质量、输入长度、设备内存和隐私约束放在同一任务里。这是教学示例，不是论文实验。
2. 用症状表把“问题现象—先检查的账本—可能改动—残留风险”连起来，帮助初学者避免把所有端侧性能问题归因于参数数量。
3. 将静态权重大小、峰值 RAM、prefill、decode、质量、能耗分开记录，是对论文指标的工程化归纳，不是统一硬件 benchmark 规范。
4. 将 MobileMoE 的结果与自定义算子、芯片、量化和真实 prompt 一起呈现，避免把端到端速度改善单独归因给 MoE 架构。

以上教学组织建议不改变原论文结果的适用范围。
