# 第二十一册 Transformer 架构演进：2026-12-25 联网复核记录

复核日期：2026-12-25。用途：为第 21 册全册精修核对 2026 年线性注意力/状态压缩与序列架构公开资料，并汇总 61—95 章既有版本化来源边界。本轮未运行模型/代码/基准，未逐条在线复核所有外链。

## 1. 2026 线性注意力状态压缩

- Nazari & Rusch, On State Reduction in Linear Attention, arXiv:2602.04852v3（2026-02-04 提交，v3 2026-09-29 修订），https://arxiv.org/abs/2602.04852 。摘要分析 key/value 如何塑造递归状态秩，指出训练后的线性注意力状态可能呈低秩/容量未充分利用；提出在预训练后对 key/query 矩阵做硬件感知结构化剪枝（包括秩揭示 QR 的剪枝），在多种模型规模上报告递归状态常可近似减半、语言建模困惑度温和上升，并保持部分下游表现。
- 写入第 71 章 71.4.2，说明它支持“状态可压缩”但并非任意递归模型/任务的无损保证；剪枝/内核兼容/任务退化需按目标模型测量。

## 2. Mamba-3（已在第 50 章引用）

- Lahoti 等, Mamba-3: Improved Sequence Modeling using State Space Principles, arXiv:2603.15569（2026-03-16 提交），https://arxiv.org/abs/2603.15569 。摘要从推理效率出发，针对线性模型在状态跟踪等任务上的不足和硬件低效，提出三项方法改进。第 50 章已按预印本引用其 1.5B/检索/状态跟踪等条件；本轮再次核对标题/日期，不把二手文章数字写入正文。

## 3. 既有 2026 版本化来源（保留边界）

- 第 60—78 章已有 Kimi KDA/Gated DeltaNet/Gated MLA/NoPE/混合 attention、DeepSeek V4 CSA/HCA、mHC、Attention Residuals 等专题及引用；第 79—95 章按固定模型卡/配置/报告讨论 Mistral Small 4、Step 3.5 Flash、DeepSeek V4.1/V4 Flash Vision-Exp、K2-Horizon、Qwen3.8-Flash-Next、GLM-5.2/5.3-Flash、GPT-OSS、Kimi K3/K2.6/K2.7、Qwen3-Omni/3.5-Omni、Qwen3-VL、Gemini 4 Argon 等。
- 这些材料中的参数/层表/量化/窗口/benchmark 数字仅支持各自模型 revision、数据、训练、评测/实现条件；未独立复现，模型名/arch 类别不能补全未披露的路由/编码器/训练配方。

## 4. 使用边界

- 二次文章（如 2026 架构综述的二手总结）只用于检索线索，不作为数字或架构事实来源；正文以论文摘要/模型卡/配置/官方报告为准并标注日期。
- 本轮未做 GitHub/PDF 渲染、外链全量在线打开、代码/模型运行或 PDF 重建；架构对比/性能结论仍需目标模型、数据和硬件实测。
