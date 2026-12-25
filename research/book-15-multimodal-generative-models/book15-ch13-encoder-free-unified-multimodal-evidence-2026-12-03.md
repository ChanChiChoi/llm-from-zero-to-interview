# 第十五册第十三章：Encoder-free 统一多模态证据

核对日期：2026-12-03

## 研究范围与检索

核对本章需要界定的几个问题：`encoder-free`、`unified`、`native` 和 `end-to-end` 是否能互相推出；模态前端、tokenizer、patchifier、位置、mask、训练目标和部署 processor 各自负责什么；共享主干在哪些条件下减少桥接、又可能把计算和故障责任转移到哪里。

本轮检索 arXiv 原始论文、Google Research 作者说明、Hugging Face Transformers 固定版本文档及 OWASP GenAI 官方风险条目；搜索词包括 `encoder-free unified multimodal tokenizer patchifier`, `unified multimodal tokenization shared transformer image text audio`, `multimodal processor chat template video frame sampling`, `multimodal bottleneck transformer fusion compute`, `Qwen3-VL technical report positions timestamps` 和 `Qwen3.5-Omni technical report AuT vision encoder`。下列来源分别核对了摘要或架构/接口章节，不把单一系统结果外推为普遍结论。

## 机制与架构证据

- **Chameleon**：[论文 v2](https://arxiv.org/abs/2405.09818v2)，Chameleon Team，2025-03-21 修订。摘要支持 early-fusion、token-based 的图文混合模型能处理图文交错输入与输出。它不支持把所有“token-based”都解释成没有 tokenizer，更不证明所有模态都采用同一前端。
- **Unified-IO 2**：[论文 v1](https://arxiv.org/abs/2312.17172v1)，Lu et al.，2023-12-28。论文把图像、文本、音频、动作和框等映射到共享语义表示，再用一个 encoder-decoder Transformer 处理。它说明统一任务表示和共享主干可以同存；摘要并未称所有 modality tokenizer/processor 都被取消。
- **Emu3**：[论文 v1](https://arxiv.org/abs/2409.18869v1)，Wang et al.，2024-09-27。论文报告将图像、文本和视频离散 token 化后，以单一 Transformer 和 next-token 路线建模。论文结论只适用于其模型、训练和评估设置；不能推断离散化无损或各模态 token 的成本相同。
- **Show-o**：[论文 v7](https://arxiv.org/abs/2408.12528v7)，Xie et al.，2025-09-08 版本。论文把自回归和离散 diffusion 组合在同一 Transformer 路线中，支持理解与生成任务。它具体说明统一主干不必意味着统一生成目标。
- **Transfusion**：[论文 v1](https://arxiv.org/abs/2408.11039v1)，Zhou et al.，2024-08-20。论文报告语言 next-token loss 与连续图像 diffusion 在混合序列训练中结合，并明确保留 modality-specific encoding/decoding layers。它支持“共享 Transformer 不等于无专属模块”。论文里的性能与计算陈述仅适用于原文规模、数据和实验。
- **ImageBind**：[论文 v2](https://arxiv.org/abs/2305.05665v2)，Girdhar et al.，2023-05-31。论文研究六种模态的共同 embedding，并使用各模态 encoder/投影形成对齐空间。共同 embedding 空间不等于统一 token 序列或共享自回归主干。
- **Qwen3.5-Omni**：[技术报告 v2](https://arxiv.org/abs/2604.15804v2)，Qwen Team，2026-04-21。架构表列出 AuT 音频 encoder、SigLIP2 视觉 encoder、Thinker/Talker、MTP 与 Code2Wav；视觉和音频输入仍经过公开报告中的专用前端。该报告能支持这一特定模型版本的公开组件，不能代表所有 omni/native 模型。
- **Qwen3-VL**：[技术报告 v2](https://arxiv.org/abs/2511.21631v2)，Qwen Team，2025-11-27。报告公开其视觉 token、时空位置和视频时间对齐设计。这里引用它说明位置、时间戳和特征层级仍需按具体模型查证，不把其设计写成所有 VLM 的标准。

## 教学和工程解释来源

- **Multimodal Bottleneck Transformer**：[原论文 v3](https://arxiv.org/abs/2107.00135v3)，Nagrani et al.，2022-11-30；[Google Research 作者说明](https://research.google/blog/multimodal-bottleneck-transformer-mbt-a-new-model-for-modality-fusion/)，2022-03-15。论文和作者说明解释了完整 pairwise cross-attention 与少量 fusion bottleneck 的差别，并在音视频分类基准报告了计算和效果。结果属于特定任务和配置；本章仅用它展示“跨模态在哪些层、通过多少信息交互”也是独立设计轴，不声称 bottleneck 总是更优。
- **Hugging Face Transformers 5.22.1**：[多模态 chat templates](https://huggingface.co/docs/transformers/v5.22.1/en/chat_templating_multimodal)，固定版本文档，核对 processor 如何组织文字/图像/音频/视频消息及视频抽帧参数。文档支持该库的接口和数据结构示例，不保证某个模型处理了全部媒体，也不替代服务端 processor 实测。
- **OWASP GenAI LLM Top 10 2026**：[LLM01 Prompt Injection](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM01_PromptInjection.md)，2026 版官方风险条目。条目将多模态内容列为提示注入来源并建议纵深防御；它不是某种模型控制的效果实测。

## 证据边界

- 本章的 patch 数、行列金额、loss 数值和 attention softmax 均为教学构造，帮助读者追踪表示和控制关系；不是模型配置、基准或服务实测。
- “统一”要拆为接口、表示、主干、训练目标和输出路径。“encoder-free”不是足以描述完整数据路径的单一保证；必须说明减少的是哪种独立 encoder，哪些 patchifier、tokenizer、codec、projection 和 decoder 仍然存在。
- 同一 hidden size、token 序列或公开 API 都不能单独证明空间语义对齐、跨模态信息使用或内部参数共享。要核验具体 processor revision、实际输出结构、位置和 mask，以及任务级反事实证据。
