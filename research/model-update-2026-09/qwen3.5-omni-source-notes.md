# Qwen3.5-Omni 架构来源与证据记录

**检索日期：** 2026-11-26  
**研究对象：** Qwen Team《Qwen3.5-Omni Technical Report》v2（arXiv:2604.15804v2，2026-04-21）中的 Thinker/Talker、AuT、TM-RoPE、显式时间戳、ARIA 与语音码流架构。  
**研究问题：** 两个主干如何分工；AuT 的表示时间粒度如何形成；模型怎样把可读时间码与位置 ID 组合；ARIA、MTP 和 Code2Wav 各自处理什么对象；哪些细节未被公开报告支持。

## 检索范围与方法

- 平台：arXiv HTML、网络搜索、LREC 2026 多模态教程 PDF、Trustworthy AI Lab 技术文章。
- 检索词：Qwen3.5-Omni Technical Report v2 ARIA Adaptive Rate Interleave Alignment AuT；Qwen3.5 Omni ARIA explained；Qwen3.5 Omni lecture notes ARIA audio token interleave tutorial。
- 主报告阅读范围：架构 §2.1—§2.5，重点核对 AuT、Perception、Audio-visual Timestamp、Speech Generation、Streaming Generation with ARIA，以及 Figure 2、Figure 3 图注。报告全文检索 ARIA 与 ablation；v2 未找到独立 ARIA 消融段落。
- 版本对照：Qwen Team《Qwen3-Omni Technical Report》v1（2025-09-22）中 AuT 12.5 Hz / 约 80 ms 的公开表示粒度，用于与本报告区分版本。

## 主要证据：Qwen3.5-Omni Technical Report v2

来源：[Qwen3.5-Omni Technical Report v2](https://arxiv.org/html/2604.15804v2)，Qwen Team，arXiv:2604.15804v2，2026-04-21。

### Thinker、Talker 与 AuT

- 报告称 Thinker 与 Talker 都采用 Hybrid Mixture-of-Experts 架构。Thinker 接收文本、音频、图像和视频的表示并负责文本生成；Talker 在多模态上下文及文本条件下生成流式语音。该架构报告没有给出足以在本章还原每一层布局、专家路由规则或完整张量接口的信息。
- AuT 是从头训练的 Transformer 音频编码器。报告称其 filter-bank 特征经四个 Conv2D 块总计下采样 16 倍，再进入 self-attention 层，输出率为 6.25 Hz，即约每 160 ms 一个表示位置。动态 attention window 训练用于兼顾实时 prefill cache 与离线音频理解；报告未披露可据以复写的完整窗口日程。
- 报告披露 AuT 使用由 Qwen3-ASR 生成的 audio-text pairs 训练，规模约 4,000 万小时，并说明多语种范围。该训练规模属于模块训练证据；章节不复述完整训练课程或数据账本。
- 与 Qwen3-Omni v1 的 12.5 Hz / 约 80 ms 相比，Qwen3.5-Omni v2 的 6.25 Hz / 约 160 ms 是输入表示粒度的版本差异。两者都不是首包或端到端响应延迟。

### 时间位置与显式时间戳

- 报告保留 TM-RoPE，并指出长视频直接使用绝对时间 temporal position ID 会令视觉 patch 的 ID 过稀，削弱长程时间建模；依赖各帧率均匀的大规模训练样本也会增加数据构造成本。
- 报告在每个 video 或 audio-video temporal patch 前加入以秒为单位的格式化文本时间戳；音频序列另以随机间隔插入 timestamp。这样让模型同时接触显式可读的时间码和位置编码线索。
- 音频 temporal ID 每 160 ms 一个位置；视频 temporal ID 按实际 timestamp 动态调整到一致的 160 ms 时间分辨率。视频帧的 height/width ID 沿用静态图像的位置组织。多模态位置编号连续衔接，后续模态从前一模态最大 position ID 加一开始。
- 报告没有给出可通用于所有实现的 timestamp 到 temporal ID 的毫秒取整公式。timestamp 是输入时间锚点，不是检索器，也不保证帧采样、音画同步或事件定位正确。

### ARIA、RVQ、MTP 与 Code2Wav

- ARIA 全称 Adaptive Rate Interleave Alignment，将常规双通道语音生成改写为文本 token 与 speech token 的单流交错。官方报告定义的约束是：任一生成前缀中累计的 speech-to-text token ratio 不超过相应样本的 item-level global ratio。报告明确将其与 MFA-derived alignment、固定交错率区分。
- Talker 在逐帧路径中预测 RVQ 多码本语音表示；MTP 为当前帧输出 residual codebooks；因果 ConvNet（Code2Wav）增量合成对应 waveform。三者的对象层次不同：ARIA 管文本/语音 token 序列的交错速率，MTP 管当前 RVQ 帧的残差码本，Code2Wav 管 codec 表示到波形的解码。
- 报告将减少漏词、误读和数字歧义等表述为作者对 ARIA 作用的描述。由于 v2 中没有检索到独立 ARIA 消融，不能把模型整体语音质量或延迟数字归因于 ARIA 单组件，也不能把前缀比例约束写成逐词对齐、内容正确或自然度保证。
- 报告没有公开足以复现所有语言样本级 ratio 计算的完整定义、分布和训练目标细节。章节中的小比例序列仅是教学设定，不能冒充官方训练 ratio 或实际模型输出。

## 教学与解释来源

- [Multilingual and Multimodal LLMs in the Wild，LREC 2026 tutorial PDF](https://mm-llms-in-the-wild.github.io/content/LREC_2026_tutorial_mllm_in_the_wild.pdf)，阅读其中 Qwen3.5-Omni 架构图区域（HTML 抽取约第 7686—7737 行）。该图把 Hybrid MoE Thinker/Talker、AuT、Vision Encoder、MTP 与 streaming codec decoder 放入同一张输入输出图中，适合发现系统级信息流的呈现方式；报告文字优先用于精确机制和证据判断。
- [Qwen Series — Trustworthy AI Lab](https://trustworthyai.co.kr/article/2026/qwen-series-eng/)，Jaeyun Yoo、Chaewon Yoon，Chung-Ang University，2026-07-31；阅读 Qwen3.5-Omni 的输入序列和实时语音段落。文章按输入表示、Thinker/Talker 和 ARIA 组织讲解，适合作为结构与白话层次参考。其 ARIA 段落对 text/codec ratio 的自然语言方向与紧邻公式不一致；本记录和正文采用主报告明确的 speech-to-text ratio 定义，不依赖该二手 ratio 表述。
- 搜索发现的 Open Models Almanac《Hearing, speaking and keeping time》提供了音频表示、时间和流式输出的综合讲解线索；本轮网页读取缓存不可用，未用其内容支持事实或教学结论。

## 章节映射与跨册边界

第二十一册第 93 章依次讲 Hybrid MoE Thinker/Talker、AuT 编码粒度、TM-RoPE 与显式 timestamp、ARIA 前缀速率约束、RVQ/MTP/Code2Wav 输出路径，并用标明为合成的音视频输入走查这些组件。一般多模态预处理和 RVQ/codec 原理交第十五册；训练课程交第五册；Agent 宿主交第十七/二十册；运行时、首包和 serving 测量交第六/二十四册。本章不把报告延迟、API、榜单、benchmark 或训练数据规模当作架构机制。
