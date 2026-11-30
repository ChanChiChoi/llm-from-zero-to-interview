# 第 93 章 Qwen3.5-Omni：ARIA、AuT 时间粒度与流式语音

本章以 Qwen Team《Qwen3.5-Omni Technical Report》v2 为固定对象，解释多模态输入怎样经过 Thinker 形成文本理解与语音条件，AuT 如何产生较稀疏的音频表示，显式时间戳怎样与 TM-RoPE 共用时间信息，以及 Talker 怎样以 ARIA 组织文本/语音 token、再通过 MTP 与 Code2Wav 产出音频。本章面向已理解 Transformer、token 与基本多模态输入的读者，目标是能沿一段合成音视频请求追踪输入、位置、生成和解码的数据流。Qwen3-Omni v1 的 12.5 Hz/约 80 ms 与本版 6.25 Hz/约 160 ms 是不同版本的表示粒度，不能混作端到端延迟。训练 recipe 交第五册，通用多模态输入与 RVQ/codec 交第十五册，Agent 宿主交第十七/二十册，serving 与计时交第六/二十四册。来源和未披露边界见[Qwen3.5-Omni 架构来源记录](../../../research/model-update-2026-09/qwen3.5-omni-source-notes.md)。

## 93.1 Hybrid MoE Thinker 与 Talker：共享主干中的不同职责

本节建立 Qwen3.5-Omni 的模型内信息路径。技术报告称 Thinker 与 Talker 都采用 Hybrid MoE Transformer，但输入组织与工作职责不同：Thinker 接收经各模态编码的表示并产生文本，Talker 在多模态上下文和文本条件下生成流式语音。章内只据报告所披露的结构描述，不从“Hybrid”名称补出未披露的具体层排列、专家数量或路由配置。

### 93.1.1 多模态输入怎样形成 Thinker 可处理的表示

本小节组织文本、音频、图像和视频进入模型的表示路径：文本经 tokenizer，音频经 AuT，视觉帧经视觉编码器；Thinker 将这些输入放入统一的多模态上下文。关注表示对象与模块交接，不重讲通用媒体解码、视觉 patch 预算或完整输入 API。

### 93.1.2 Thinker 与 Talker 在理解和语音生成间怎样交接

本小节说明 Thinker 负责多模态理解与文本响应，Talker 负责结合文本、历史文本及多模态上下文生成语音。报告确认这些条件信息参与 Talker，但章节不把它们都缩写成同一种 hidden state，也不猜测未披露的完整张量接口。

### 93.1.3 两个 Hybrid MoE 主干有哪些公开结构边界

本小节解释“二者均为 Hybrid MoE”能支持的结构判断，并区分报告的架构类别披露与具体 block、专家分配和路由细节。关于长上下文效率的作者主张不能替代指定硬件上的计算、内存或 serving 测量。

## 93.2 AuT：从音频特征到每 160 ms 一个表示位置

本节讲清输入音频如何压缩成 Thinker 可处理的序列表示。Audio Transformer（AuT）从 filter-bank 特征出发，经四个 Conv2D 块总计下采样 16 倍，再进入 self-attention 编码，报告给出 6.25 Hz 输出率。重点是表示形成机制及其时间粒度，而不是重复训练语料账本或把表示率误读为响应延迟。

### 93.2.1 波形特征如何进入 AuT 编码器

本小节将波形、filter-bank 特征和 AuT encoder 的输入输出边界串起来，说明 AuT 在本模型中承担音频理解侧编码器角色。采样、特征提取的通用背景保持简洁，详细媒体预处理由第十五册主讲。

### 93.2.2 四个 Conv2D 块怎样把时间序列压到 6.25 Hz

本小节说明四个 Conv2D 块合计进行 16 倍下采样，输出再进入 self-attention 层，得到约每秒 6.25 个表示位置。必要时可用一个明确标为估算的短音频片段说明表示数量；不补造每个卷积块的 stride 或 padding。

### 93.2.3 动态 attention window、160 ms 粒度与前代差异

本小节将动态 attention window 训练机制与实时 prefill-cache 和离线音频理解两种使用形态联系起来，同时指出报告未给出完整窗口日程。与第 91 章的 Qwen3-Omni v1 相比，6.25 Hz/约 160 ms 对照 12.5 Hz/约 80 ms，只说明编码表示节奏变化，不推出首包、chunk 或用户听到首音的时间。

## 93.3 TM-RoPE 与显式时间戳：两种可共同使用的时间线索

本节解释显式秒数文本和 temporal positional ID 的职责为何不相同。TM-RoPE 为多模态表示提供位置关系，秒数格式时间戳提供模型可读取的绝对时间锚点；它们共同组织音视频输入，但不补回缺失帧、不替代语义理解，也不构成保证检索正确的独立工具。

### 93.3.1 长视频绝对 temporal ID 的稀疏问题

本小节以报告指出的问题为中心：若直接把长视频绝对时间编码成 temporal position ID，视觉 patch 的 ID 可能过稀，削弱长程时间建模；按多种帧率建立均匀样本也提高数据构造成本。由此引出增加显式 timecode 的设计动机，不将动机改写为已证明的通用效果。

### 93.3.2 秒数文本怎样附加到视频与音视频 temporal patch

本小节说明报告在 video 或 audio-video temporal patch 前加格式化秒数文本，并在音频序列中随机间隔插入时间戳。读者应区分“时间戳是序列中的文本内容”和“TM-RoPE 是位置计算”；具体动态帧采样和媒体时间清洗不在本章展开。

### 93.3.3 音频 160 ms 时间位置与按真实时刻调整的视频位置

本小节说明音频 temporal ID 以 160 ms 为粒度，视频 temporal ID 根据帧的实际 timestamp 动态调整到同一分辨率；图像/视频帧内 height、width 位置沿用空间位置表示。报告未给出所有变体共享的毫秒到 ID 取整公式，正文应保持这一未知边界。

### 93.3.4 多模态位置编号连续化及其含义边界

本小节解释跨模态 position numbering 连续衔接的作用，并把序列位置编号、真实时间码和帧内空间坐标分开。连续编号不等于时间戳到 temporal ID 的换算规则；显式秒数也不保证实际帧采样、音画偏移或模型事件判断正确。

## 93.4 ARIA：以样本级全局比例约束交错语音

本节聚焦文本 tokenizer 与 speech codec tokenization rate 不一致时的流式生成问题。ARIA 将传统双通道组织改成单条文本/语音交错流，并限制每一个已生成前缀的累计 speech:text token ratio 不得超过该样本对应的全局 ratio。该约束允许不固定的交错节奏，但不能写成 MFA 逐词强制对齐或内容正确性保证。

### 93.4.1 文本 token 与 speech token 为什么不能机械一对一推进

本小节解释两类 token 表达的信息密度和序列速率不同，同一个文字片段可能对应不同长度的语音 token 序列，固定节拍会使跨语言和流式同步变得僵硬。ARIA 所解决的是序列组织和速率失配，不重讲 TTS 声学建模。

### 93.4.2 任意生成前缀如何受 speech:text 全局比例约束

本小节阐明官方报告的方向与作用对象：对每个生成前缀计累计 speech token 相对 text token 的比例，不能越过对应样本级全局上限。可以用小比例、合成 token 序列逐步检查每个前缀，但比例数值与序列必须明确为教学设定，不能冒充训练数据或真实输出。

### 93.4.3 自适应交错不是固定 schedule、MFA 对齐或质量保证

本小节比较 ARIA 与固定每 N 个 text token 插入 speech token，以及 MFA-derived 对齐路径的区别。报告称其有助于跨语言灵活对齐并减少流式不稳定问题，但没有独立 ARIA 消融；比例约束本身不提供逐词时间戳、漏词为零或发音必然正确的保证。

## 93.5 RVQ、MTP 与 Code2Wav：从语音码本到波形

本节沿 Talker 输出对象逐步区分帧级码序列、当前帧的残差码本和波形解码。RVQ 是语音 codec 表示，Talker 自回归推进语音帧序列，MTP 为当前帧输出 residual codebooks，因果 ConvNet Code2Wav 再将可用码转换为波形。通用 RVQ 与 codec 数学由第十五册展开。

### 93.5.1 Talker 使用 Audio Tokenizer 产生的 RVQ 表示

本小节说明 Talker 的语音输出对象是 Qwen3.5-Omni-Audio-Tokenizer 产生的 RVQ token，而非原始波形或文本 token。简要唤回多码本表示音频信息的作用，避免把量化算法、音质率失真和通用 codec 设计重复写入本章。

### 93.5.2 MTP 为当前语音帧补出 residual codebooks

本小节说明报告将 MTP 描述为在 Talker 的多码本自回归生成路径中，为当前帧输出 residual codebooks。该职责指向码本层次，不表示 MTP 与 ARIA 是同一个机制，也不由“MTP”名称推出所有码本一次全并行或端到端首包收益。

### 93.5.3 因果 ConvNet Code2Wav 怎样增量合成波形

本小节解释 causal ConvNet codec decoder 消费已生成的 codec 表示并合成对应 waveform，使输出可随码序列逐步形成。不得把 AuT 输入编码器与 Code2Wav 输出解码器混为一谈，也不扩展网络传输、播放器 packet 或缓冲协议。

### 93.5.4 ARIA、MTP 与 Code2Wav 分别约束哪一层对象

本小节并列三种机制的对象范围：ARIA 组织 text/speech token 的单流交错比例，MTP 预测当前 RVQ 帧的残差码本，Code2Wav 将码本表示解成波形。该对照用于避免把时间调度、帧内表示和声学渲染误称为一种“流式加速”。

## 93.6 一段合成音视频如何经过模型，以及证据边界

本节把输入时间位置和语音输出路径放回同一条示例轨迹，帮助读者从组件清单转向可追踪的信息流。所有片段内容和回答均标记为合成教学设定；具体采帧、ID 取整、ARIA 样本 ratio、Talker tensor 与实时测量按报告未披露边界处理。

### 93.6.1 三个视频时刻、一段音频与文本问题如何进入 Thinker

本小节选一段约数秒、含少量视频帧与同步音轨的合成片段，分别跟踪文本 tokenizer、视觉编码器和 AuT 输出。记录可读秒数时间戳、音频 160 ms 表示粒度、视频动态 temporal ID 与帧内 h/w 位置；标注哪些是报告机制、哪些是教学估算、哪些换算公式仍未知。

### 93.6.2 从 Thinker 文本回答到 Talker 的可增量波形

本小节以一个假设的简短文本回答为锚点，跟踪 Talker 如何在多模态上下文和文本内容条件下安排 interleaved text/speech tokens，再让 MTP 补当前帧残差码本、Code2Wav 合成波形。具体回答、token 序列与波形都不得伪装为模型实测输出。

### 93.6.3 架构报告支持的判断、未知结构与跨册承接

本小节归纳可以直接确认的架构组件、时间位置和码流机制，列明 timestamp-to-ID 映射、完整 ratio 学习细节、精确张量接口和组件独立效果未被公开报告充分给出。训练、通用媒体/codec、宿主 Agent 和 serving 由对应书册主讲；本章不从 benchmark、产品 API 或作者服务延迟倒推模型结构。
