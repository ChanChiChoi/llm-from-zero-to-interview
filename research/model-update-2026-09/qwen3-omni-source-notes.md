# Qwen3-Omni 架构来源与证据记录

**检索日期：** 2026-11-26  
**研究对象：** Qwen Team《Qwen3-Omni Technical Report》v1（2025-09-22）所描述的 Thinker-Talker、AuT、TM-RoPE 与流式语音生成架构；固定 revision 官方 README 用于辨认公开 artifact。  
**检索问题：** 音频、视觉和文本表示如何进入 Thinker；TM-RoPE 如何表达模态位置与时间；Talker、MTP、Code2Wav 之间的公开数据路径是什么；哪些关于文本条件和 MTP 的简写会超出来源。

## 检索范围

- 检索平台：arXiv、GitHub、Qwen 官方发布页、公开课程讲义、vLLM-Omni 与 SGLang-Omni 文档、公开技术博客/论文摘要索引。
- 检索词：Qwen3-Omni Technical Report、Thinker Talker architecture、AuT encoder 12.5 Hz、TM-RoPE timestamp 80 ms、Talker high-level text representations、MTP fixed-step autoregressive、Qwen3-Omni tutorial slides、Qwen3.8-Omni architecture。
- 深读材料：arXiv 技术报告 v1 的架构、预训练、后训练及 Figure 2；固定版本的官方 GitHub README；LREC 2026 教学讲义中的架构图和 AuT 单元。服务框架资料仅用于识别跨册边界，不作为 Qwen3-Omni 原始结构定义。

## 核心事实与证据范围

### 技术报告 v1：公开模型结构

主要来源：[Qwen3-Omni Technical Report v1](https://arxiv.org/html/2509.17765v1)，Qwen Team，arXiv:2509.17765v1，2025-09-22。已阅读架构 2.1–2.5、预训练第 3 节、后训练第 4 节及相应图表。

- Thinker 和 Talker 都采用 MoE Transformer。表 1 报告 Thinker 为 30B-A3B，Talker 为 3B-A0.3B；这些分别是组件级总参数/激活参数口径。
- 表 1 报告 AuT 约 650M、SigLIP2-So400M 视觉 encoder 约 540M、MTP 约 80M、Code2Wav 约 200M。正文对视觉 encoder 另写约 543M，应保留其近似和表述差异，不宣称精确对账。
- AuT 是从头训练的 attention encoder-decoder；Qwen3-Omni 使用其 encoder 作为音频 encoder。报告称其在约 20M 小时监督音频上训练，训练数据约为中英文伪标注 ASR 80%、其他语言 ASR 10%、音频理解 10%；filter-bank 特征经 Conv2D 八倍下采样，表示率为 12.5 Hz，动态 query window 覆盖 1–8 秒。
- 报告描述音频输入重采样到 16 kHz，转换为 128 通道 mel 特征，窗口 25 ms、步长 10 ms。音频表示约每 80 ms 一个位置。原始 mel hop、encoder 表示间距和端到端首包时间是不同量。
- 视觉 encoder 复用 Qwen3-VL 路径，初始化自 SigLIP2-So400M；视频使用动态帧率取帧。图像和视频帧空间表示、AuT 音频表示和文本 token 最终都参与 Thinker 输入。
- TM-RoPE 将位置因素拆成 temporal、height、width 三轴，交错分配 24、20、20 个 rotary angles。文本三轴位置 ID 相同；音频增加约每 80 ms 的绝对 temporal ID；静态图像的 temporal ID 固定、空间位置按行列表示；视频 frame temporal ID 根据实际 timestamp 调整，帧内位置按行列表示。模态位置编号连续衔接。
- 报告将 Qwen3-Omni 的时间对齐描述为基于 timestamp 的 temporal IDs，并与 Qwen2.5-Omni 固定两秒块比较。报告未披露足够信息来确定一个通用的毫秒向下取整、jitter 校正或丢帧插补公式。
- Talker 逐帧产生 codec 表示：主干使用当前帧聚合 codec features，由 linear head 预测第零码本；MTP 产生其余 residual codebooks。MTP 在 2.5 节被描述为 fixed-step autoregressive dense Transformer，因此不能仅由 Multi-Token Prediction 名称推出全部 residual codebooks 一次完全并行生成。
- Code2Wav 被描述为轻量 causal ConvNet codec decoder，使用左侧上下文增量还原波形。该模块承担输出 codec 表示到 waveform 的解码，不是输入音频 encoder。
- 报告表 1 和 2 的 234/547 ms 等数字属于发布方在指定配置下的首包延迟计算/测量口径，不能从 12.5 Hz 或 80 ms 表示粒度推导。服务框架端到端测量另有硬件、负载、版本、实现和计时边界。

### Thinker/Talker 的文本路径描述存在报告内部差异

同一技术报告不同位置的描述不完全一致：

1. 2.1 节称 Talker 不再消费 Thinker 的 high-level text representations，而只以 audio/visual multimodal features 为条件；若需要，外部模块可介入 Thinker 文本，并经 controlled preprocessing 把文本提供给 Talker。
2. 2.4 节称多轮 speech synthesis 中 Talker context 包括 historical textual tokens、multimodal representations 和 current-turn streamed text。
3. 2.5 节谈异步 chunked prefilling 时称 Thinker 当前 chunk 的 high-level representations 会预填入 Talker；Figure 2 图注也以 Thinker high-level representations 传向 Talker 作概括。

报告没有给出足以精确调和这几种说法的完整 tensor-level interface。可以确认文本内容和多模态上下文都与 Talker 条件有关，但不能把 discrete text tokens、streamed text、hidden representations 合并成同一对象，也不能断言某一条是所有路径唯一实现。正文保留该来源边界。

### 固定版本官方模型 README

[QwenLM/Qwen3-Omni README](https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/README.md)，固定 commit e4235853125589c789f06a2dd83e9f4126df5e9d。

- Instruct 含 Thinker 与 Talker，可处理音频、视频和文本输入并输出音频及文本。
- Thinking 含 Thinker，处理音频、视频、文本输入并输出文本。
- Captioner 从 Instruct 下游微调，针对音频输入生成文本 caption，公开描述中含 Thinker。
- README 的模型使用、当前 backend 支持和 API 指南属于仓库/实现/服务层资料，不作为稳定模型架构定义。后续仓库状态应按具体 revision 和访问日期重新检查。

## 教学与实现材料

- [LREC 2026 tutorial: Multilingual and Multimodal LLMs in the Wild](https://mm-llms-in-the-wild.github.io/content/LREC_2026_tutorial_mllm_in_the_wild.pdf)，公开教学 slides。含 AuT 单元、Qwen3-Omni Thinker-Talker 示意图及多模态输入/输出流程，可用于发现图示教学路径；精确结构以技术报告为准。讲义图中的视觉并列码本流是示意，不能覆盖报告对 MTP 固定步数自回归的文字说明。
- [vLLM-Omni Architecture Overview](https://docs.vllm.ai/projects/vllm-omni/en/stable/design/architecture_overview/) 将 Thinker、Talker、Code2Wav 映射为服务执行 stages，并分别讨论 batching、cache、placement 与 serving metrics。适合第二十四册的 runtime 路径，不用于证明所有 Qwen3-Omni 架构/部署都必须按其 stage 切分。
- [SGLang-Omni Qwen3-Omni cookbook](https://sgl-project.github.io/sglang-omni/cookbook/qwen3_omni.html) 展示其文档版本中的 text-only/speech pipeline、stage placement 和支持组合。这是不断变化的框架实现，不作为 v1 报告的通用模型结构定义。
- 搜索发现的独立技术摘要包括 [Feiyue KB 对报告的阅读笔记](https://zhaifeiyue.github.io/papers/2509.17765/detail.html) 与 [Qwen3-Omni 技术报告主题摘要](https://summary-of-some-paper-in-cuda.readthedocs.io/en/latest/multimodal/Qwen3-OmniTechnicalReport/)。前者本轮打开时缓存不可取，后者属二手总结；没有用作事实依据，核心主张均回核 arXiv 原文。

## 版本和范围边界：后续 Qwen3.8-Omni

[Qwen3.8-Omni: Towards Native Omni-Modal Agents](https://arxiv.org/abs/2609.25611)，Qwen Team，2026-09-22，及[官方发布页](https://qwen.ai/blog?id=qwen3.8-omni-flash&trk=public_post_comment-text)描述另一个后续模型 Qwen3.8-Omni-Flash。报告称它沿用 Qwen3.8-Next 的稀疏 MoE 架构、扩展至 1M context，并加入原生多模态联合训练及更长程的多模态 Agent 任务。该版本不能回填成 Qwen3-Omni v1 的结构；它的章节归属需结合现行 Book21 设计另行审视。

该后续来源仅用于确立版本时间边界和避免跨模型倒灌。其 benchmark 与发布方能力主张未在本研究记录中逐项审计，不用于 Qwen3-Omni v1 的性能比较。
