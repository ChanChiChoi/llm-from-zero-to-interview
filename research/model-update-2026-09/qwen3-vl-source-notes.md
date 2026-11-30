# Qwen3-VL 视觉架构来源记录

## 研究问题与范围

本记录为第二十一册第 92 章核验 Qwen3-VL 的视觉输入路径、Interleaved-MRoPE、DeepStack 与视频时间戳。事实核对以 Qwen Team 技术报告 v2 为主；课程笔记和教材用于发现适合初学者的解释关系，不用于替代架构证据。本章不把训练课程、Agent 奖励、产品榜单、GUI 宿主执行或 serving 验收写成模型内部结构；相应主题分别由第五、十七、二十、六和二十四册承接。

## 检索记录

- 检索日期：2026-11-26。
- 平台：arXiv、GitHub。
- 检索主题及词组：Qwen3-VL Technical Report v2 architecture; Interleaved MRoPE frequency allocation; Qwen3-VL DeepStack intermediate ViT features ablation; Qwen3-VL video timestamp temporal patch; MRoPE lecture notes; multimodal model teaching notes。
- 核验步骤：打开 Qwen3-VL 报告 v2 的架构 §2、DeepStack §2.2、Video Timestamp §2.3 和消融 §5.12.2；交叉阅读相关位置编码分析和原始 DeepStack 论文；用课程与教材材料比较概念铺垫方式。

## 主要证据

### Qwen3-VL Technical Report v2

- 来源：Qwen Team，[Qwen3-VL Technical Report v2](https://arxiv.org/html/2511.21631v2)，arXiv:2511.21631v2，修订日期 2025-11-27；本轮阅读 §2、§2.1—§2.3、§5.12.2。报告于 2025-11-26 首次提交。
- 支持：模型家族采用 vision encoder、MLP vision-language merger 和基于 Qwen3 的 LLM 三模块结构；默认视觉编码器为 SigLIP2-SO-400M，小型 2B/4B 模型用 SigLIP2-Large 300M；动态分辨率输入配合视觉编码；两层 MLP 将 2×2 视觉特征合并为一个对齐语言模型 hidden size 的视觉 token。原始 MRoPE 将时间、高度、宽度轴分到不同子空间并分配不同旋转频率；Interleaved-MRoPE 在维度间交错 t/h/w，使各轴同时覆盖低、高频段。DeepStack 从视觉 Transformer 的三个中间层选取特征，经专用 merger 投影为视觉 token，并加到语言模型最初三层对应 hidden states。视频 temporal patch 前缀加入可读时间字符串，报告例子为 &lt;3.0 seconds&gt;；训练也使用秒数与 HMS 时间格式。
- 报告所述 DeepStack 消融：使用内部 15B-A2B LLM，所有模型预训练 200B tokens，直接在验证集评估且未做 post-training。表中 AVG 为 74.7→76.0，InfoVQA 71.9→74.2，OCRB 81.0→83.6，DocVQA 89.5→91.1。该组结果只支持这一实验设置中的 DeepStack 比较。
- 不支持：报告 §5.12 没有给出可单独归因于 Interleaved-MRoPE 或文本 timestamp 的受控消融；视频结果同时受训练数据规模和时间戳等变化影响，不能将整体提升归给单一结构。报告说三个 ViT 中间层，没有在架构段落给出其确切层号；本章不引用未经固定来源核对的层索引。没有公开的生产硬件成本曲线或由架构描述直接推出的延迟/吞吐收益。时间字符串是模型输入中的显式锚点，不是检索器，也不保证定位正确。

### 位置编码与 DeepStack 的补充来源

- Jie Huang et al., [Revisiting Multimodal Positional Encoding in Vision-Language Models](https://arxiv.org/abs/2510.23095)，arXiv:2510.23095，当前页面为 v3（2026-04-06 修订）。作者分析位置设计与频率分配，并提出 MRoPE-Interleave 等变体。用于理解频率分配问题；其方法实验是独立研究，不作 Qwen3-VL 报告中单组件结果的替代证据。
- Lingchen Meng et al., [DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs](https://arxiv.org/abs/2406.04334)，arXiv:2406.04334，2024-06-06。原论文以多尺度视觉 token 组注入对齐语言层；Qwen3-VL 报告说明自己的实现改为从 ViT 中间层抽取视觉 token 并注入 LLM 早期层。二者有关联但实现描述不能混为一谈。

## 教学组织来源

- [Stanford CS336 2026 Notes, Lecture 17: Multimodal Models](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-17.md)，2026-11-26 阅读。先说明视觉 token 与一维文本序列的位置差异，再引入时间/高度/宽度坐标及 Qwen3-VL 改进；用于组织解释顺序。该仓库 main 是动态入口，笔记中的示意维度顺序不作为本章对 Qwen3-VL 精确实现顺序的证据。
- [Datawhale DIY-LLM, Chapter 15: Multimodal Models](https://github.com/datawhalechina/diy-llm/blob/main/docs/en/chapter15/chapter15_Multimodal_Models.md)，2026-11-26 阅读。用于观察多模态编码、视觉 token 与融合机制的入门层次，不用来支持 Qwen3-VL 专属结构或效果主张。

## 写作映射与边界

第 92 章依次解释视觉 encoder—merger—decoder 数据流、MRoPE 三轴、Interleaved-MRoPE 的频率分配、DeepStack 的中间特征注入、显式视频时间字符串，以及四类结构线索在合成多帧片段中的对应关系。效果讨论仅引用有明确条件的 DeepStack 表；其他组件按机制说明用途和限制，不作独立收益归因。视觉 patch 与通用视频 token 预算由第十五册展开，Qwen3.5-Omni 的音频与流式生成由第九十三章承接，训练配方与宿主/serving 内容由相应书册承担。
