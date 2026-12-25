# 第六册第十五章：FP4 部署证据核对（2026-11-26）

## 研究问题与范围

核对第十五章中 NVFP4/MXFP4 的格式边界、异常值修正方法、低比特执行路径和任务质量主张。检索日期为 2026-11-26；优先查看 OCP 规范、NVIDIA 官方文档与报告、ICML 正式论文及作者预印本。研究用于解释条件和设计复测办法，不构成目标硬件实测。

## 核对结果

| 来源 | 支持的正文内容 | 证据边界 |
| --- | --- | --- |
| [OCP Microscaling Formats MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP4 使用 E2M1 payload，每 32 个连续元素共享一个 E8M0 scale；用于区分规范 MXFP4 与研究中使用不同分组的变体。 | 规范定义格式和转换约定，不定义 checkpoint 的物理 layout、目标 runtime 支持或速度。 |
| [Transformer Engine NVFP4 文档 2.21.0](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)、[硬件支持矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) | E2M1、16 元素 block 的 E4M3 scale、FP32 global scale，以及该版本的 1D/2D scaling 与硬件支持范围。 | 版本化训练 recipe 与支持矩阵不代表其他工具导出的 artifact 或任意 serving shape 都采用同一布局。 |
| [Model Optimizer 支持矩阵](https://nvidia.github.io/Model-Optimizer/guides/0_support_matrix.html) | 访问日期当时列出的 Linux per-block FP4 权重/激活量化，以及 Blackwell 及以后硬件与 TensorRT/TensorRT-LLM 部署入口。 | 动态文档会变化；支持列表不证明具体模型命中原生 kernel。 |
| [MR-GPTQ](https://arxiv.org/abs/2509.23202) | 对 MXFP4/NVFP4 使用局部 Hadamard 旋转与 GPTQ 重构补偿的研究路线。 | 论文数据绑定模型、量化设置、任务和实现；不能据此推导目标 workload 的准确率或时延。 |
| [Four Over Six，arXiv v1](https://arxiv.org/abs/2512.02010v1) 与 [Transformer Engine 2.21.0 环境变量](https://docs.nvidia.com/deeplearning/transformer-engine/envvars.html) | 论文提出对候选 scale 做 4/6 映射比较；当前环境变量文档给出默认误差度量、开关及适用 recipe 范围。 | 论文版本与当前软件接口分别记录；接口支持范围不等于所有预训练或部署场景都可用。 |
| [OAS/MBS，ICML 2026](https://proceedings.mlr.press/v306/chhugani26a.html) 与 [arXiv v1 方法细节](https://arxiv.org/abs/2603.08713v1) | 对 E8M0 粗粒度 scale 采用 overflow-aware scaling 和 macro-block scaling 的方法，以及作者所测模型与 kernel 结果。 | 增强版 MXFP4 的 1×16 局部组和 1×128 macro block 不等同于 OCP 的 1×32 MXFP4；论文结果不能直接视为生产收益。 |
| [NVIDIA Qwen3.6 W4A4/NVFP4 报告](https://nvidia.github.io/Model-Optimizer/announcements/20260916-qwen36-w4a4-qad.html) | 在 Qwen3.6-35B-A3B、4×GB200、vLLM 端点的报告设置中，W4A16 因 BF16 激活触发 Marlin 解包回退而有 10/12 shape 慢于 BF16；W4A4 在 9/12 shape 更快、部分 shape 最高 1.30×，但并发 1 的三个 shape 为 BF16 的 0.87–0.88×。报告还记录 +500 QAD 轮后 SciCode 平均输出长度增加 91%，达到 131,000 token 上限的子步骤由 0.7% 变为 3.6%。 | 数字绑定报告的模型、硬件、shape、并发、recipe 与任务，不是通用速度或输出长度承诺。 |
| [Google Technical Writing: Creating sample code](https://developers.google.com/tech-writing/two/sample-code) | 为本章静态代码示例采用“先用正文说清目的和关键路径，再逐步读代码”的写法提供编辑参考。 | 写作建议，不是学习效果实验或量化部署证据。 |

本轮没有在目标 GPU/runtime 上运行 FP4 kernel、没有执行章节示例，也没有进行读者试读。
