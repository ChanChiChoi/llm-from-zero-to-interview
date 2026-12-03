# 第十一册第八章：实时语音系统结构研究与证据

研究日期：2026-12-01

## 研究问题与范围

研究实时语音助手如何把采集中的音频、端点判断、流式识别或原生语音理解、模型响应、实际播放、用户打断和外部动作纳入一条可恢复的交互时间线。重点是系统设计中的架构选择、组件状态、用户可感知时延、端到端评估和故障边界；不重讲完整 ASR/TTS 模型算法，不把特定供应商的 API 行为当成通用协议。

本轮特别核对了级联 ASR—LLM—TTS 与原生 speech-to-speech 路线、声学 VAD 与语义端点判断、跨轮流式 ASR 状态、生成内容与实际播放内容的一致性，以及实时语音评估的协议差异。既有书稿中的模块细节和系统设计主张仍需按第十一册全部章节及跨册职责完成对照后再决定去向。

## 检索记录

- 时间：2026-12-01；语言：英文为主。
- 平台与来源：arXiv；OpenAI Realtime API 官方文档与工程文章；Google Cloud Gemini Live API 官方文档；Stanford CS224G 2026 课程讲义。
- 检索词：`real-time voice agent system design architecture native speech-to-speech cascaded ASR LLM TTS`；`site:openai.com realtime API speech-to-speech interruption turn detection official documentation`；`InteractionBench real-time speech systems benchmark 2026 arXiv 2611.02430`；`real-time voice agent architecture barge-in WebRTC official engineering blog VAD endpointing`；`streaming speech assistant evaluation latency interruption benchmark paper`；`site:ai.google.dev/gemini-api/docs/live real-time voice VAD interruption turnComplete`；`streaming ASR long silences backchannels stateful inference voice agents`；`semantic endpoint detection full-duplex speech VAD benchmark 2026`；`site:web.stanford.edu/class/cs224g realtime voice AI workshop lecture 2026`。
- 重点原文：OpenAI Realtime conversations 与 VAD 指南中的音频模式、VAD、打断与截断章节；OpenAI 低延迟语音基础设施文章；Google Cloud Live API 的 sessions、interruptions、VAD 与事件状态说明；InteractionBench 的 benchmark、harness、results 与 limitations；FD-VAD 的摘要、引言与 TurnBench 表；Stateful Inference 的状态策略、结果表；Stanford CS224G Lecture 17 的架构和练习组织。
- 筛选规则：一手论文用于核查论文方法、benchmark 协议和作者报告结果；官方 API 文档只支持其当前产品合同；参与实现团队的工程文章只支持其公开描述的架构决策；课程讲义用于观察组织和解释方式，不把其中的目标值或产品比较当作通用证据。

## 外部知识发现

### 1. 实时语音系统至少有级联与原生语音到语音两种有效架构形态

级联系统把音频分段处理为 ASR 文本，再由 LLM/编排器形成回复并交给 TTS。它能显式保留转写、业务参数和中间结果，便于分组件替换、检查和评估；各阶段的等待、误差传播、partial 修订和交接也会进入用户端延迟。原生 speech-to-speech 路线可以直接以音频为输入和输出，减少显式的 ASR/TTS 边界，并保留语气、韵律等语音信号。OpenAI Realtime 指南将无中间 STT/TTS 的 voice-to-voice 作为其产品能力，并说明这种模式可降低语音接口延迟；这属于厂商对自身系统的说明，不证明所有原生模型都比同条件级联系统更快或更可靠。

两类方案的比较应落在可观察的系统能力上：中间转写及业务字段能否复核、音频时序与语气如何处理、工具和权限由谁执行、是否需要独立替换 ASR/TTS、播放截断如何与模型会话同步，以及故障时能否在文本、人工或其他模型间降级。Stanford CS224G 2026 的工作坊将级联和原生路径并列讲授，并衔接会话凭证、媒体/数据通道、工具调用、断线恢复、成本与打断；其中“固定延迟”及“更自然/更简单”等比较没有跨系统统一评测支撑，只能作为课堂组织线索。

### 2. 声学 VAD 与语义端点判断解决不同问题

声学 VAD 判断当前是否检测到语音，静音阈值适合提供候选边界；它不能单独判断一次短暂停顿是否表示说话者已经表达完意图。OpenAI 当前 Realtime VAD 文档区分基于静音时段的 `server_vad` 和依据语义完成度估计轮次结束的 `semantic_vad`，并暴露静音长度、灵敏度或 eagerness 等产品级设置。产品设置展示了端点设计面临的等待与误截断取舍，但不构成任何业务场景的最佳阈值。

FD-VAD（2026-09-16 arXiv 预印本）研究从受限的因果音频片段直接预测 Continue/Stop 的流式语义端点方法。在作者报告的 TurnBench dev、FP≤0.10 约束下，FD-VAD 的 EOT recall 为 0.853、median commit latency 为 1,019 ms；同表 VAP 为 0.841 与 463 ms。结果说明在该任务和协议中，端点召回与提交延迟不能由单一数字概括。该论文仍是预印本，结果受训练数据、模型、候选系统、边界标注和 benchmark 约束，不能直接推断中文电话或任意生产会话质量。

### 3. 流式 ASR 的跨轮状态可能影响长静音和应答词后的识别

《Beyond Fresh Starts》（2026-08-22 arXiv 预印本）指出，受限声学记忆的低延迟 ASR 在长静音和短 backchannel（如 “mm-hm”“uh-huh”）处可能丢失前一轮的有效上下文；每轮清空状态、连续保留状态，以及把很短轮次回滚到最近一个实质轮次后的状态，是可比较的管理策略。作者在 CallHome 和 Switchboard 以及 FastConformer-114m、Nemotron Streaming 等指定设置下报告：状态保留或回滚策略降低了部分首词和总体 WER；例如 FastConformer-114m 在 Switchboard 的首词 WER 从 fresh-start 的 51.44% 降至 state-carry-over 的 35.92% / rollback 的 34.78%。这些是特定语料、模型及状态实现的实验结果，不代表任何商用 ASR 服务的表现。

这使流式识别的系统设计不仅涉及 partial/final 文本修订，还涉及音频缓存、说话轮次、跨轮上下文保留与隐私/资源成本。把语言模型对话历史保留住，并不等于识别器内部声学状态也被保留。

### 4. 播放队列与模型会话必须记录“听到了多少”

OpenAI 当前文档说明，WebRTC/SIP 路线由服务端管理音频输出缓冲，并在用户打断时截断未播放内容；WebSocket 路线由客户端播放，客户端需要立即停播，记录已实际播放的毫秒数，再发送 `conversation.item.truncate`，让模型会话去掉尚未送达用户的音频部分。响应取消的完成事件是异步状态，不能等待该事件后才停止本地播放。这个 API 示例清楚地区分音频已生成、网络已发送与用户端已播放，但属于当前产品和传输模式的具体合同。

Google Cloud Gemini Live 文档也把生成、打断和轮次完成表达为不同事件：VAD 打断会取消生成，并丢弃待执行 function call；`generation_complete` 与 `turn_complete` 不是同一个时刻；输入转写事件也不保证和模型轮次存在严格排序。跨产品可复用的架构问题是为客户端播放偏移、模型上下文、会话事件和工具副作用各自标注状态，并显式定义其同步关系；不可把“已生成”“已发送”或“播放器收到数据”直接解释为用户已听到。

### 5. 低延迟是媒体路由、连接建立和状态粘性的系统问题

OpenAI 工程团队公开描述了一种 WebRTC edge relay 加 transceiver 的基础设施：WebRTC edge 终止客户端连接，再将媒体和事件转换为内部推理、转写、语音生成、工具和编排协议。文章把连接建立、全球首跳路由、RTT、jitter、packet loss 及 ICE/DTLS 会话稳定归属列为其扩展时的约束。它说明即使实时模型很快，网络路径和会话所有权也会决定用户听到的停顿和打断时机；这是一家服务的架构决策，不是所有产品都需照搬的标准部署图。

### 6. 实时语音评估需要分别测时机、任务、互动和端到端交付

InteractionBench（arXiv v1，2026-11-02）在相同录制用户音频与统一 harness 下评估七类系统；计划每系统 221 个条目、13 个场景，最终报告 1,519 次有效评分运行。四个维度分别是对话时序、口语任务、耳语/音量和长对话 groundedness，不合成一个总分；场景涵盖停顿中不抢话、backchannel、打断后回应、保持安静、口语任务准确性和多轮事实一致性。

论文明确指出，hosted 系统的客户端时间包含代理网络延迟；不同 driver 的指令、打断注入时机、轮次释放、长静音预处理和缺失运行并不完全一致，部分 judge/人工复核也影响结果。因此它适合发现评估维度和 protocol confound，不适合作为跨产品排名、生产 SLA 或模型家族能力结论。SPEARBench（2026-07 arXiv 预印本）补充把语音自然度拆为时延、打断、语音质量、ASR 鲁棒性、语言/方言一致性、情绪自然度和人际立场等观察面；本轮只据其摘要和引言记录维度，不采用其未在本轮复核的方法或数值结论。

## 来源与证据边界

| 来源 | 类型、日期/版本及阅读位置 | 可支持的主张 | 不支持的主张与限制 |
| --- | --- | --- | --- |
| [Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations)；[Voice activity detection (VAD)](https://developers.openai.com/api/docs/guides/realtime-vad) | OpenAI 官方 API 文档；2026-12-01 查阅当前页；阅读 voice-to-voice、VAD/semantic VAD、interruption and truncation、WebSocket 流程 | 当前公开 Realtime 产品的音频交互路径、VAD 模式与配置、WebRTC/SIP 与 WebSocket 播放/截断职责 | 厂商产品接口及版本行为；不支持跨供应商协议或通用最优阈值、性能比较 |
| [Gemini Live API reference](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/live-api) | Google Cloud 官方文档；2026-12-01 查阅；阅读 Sessions、Interruptions、VAD、generation/turn-complete 与 transcription 字段 | Gemini Live 的双向媒体、事件、生成取消、待处理 function call 和输出播放队列说明 | Google 产品当前公开行为；不支持其他实时语音 API 的相同行为或通用架构结论 |
| [How OpenAI delivers low-latency voice AI at scale](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/) | Yi Zhang、William McDonald；OpenAI 工程文章；2026-12-01 查阅；阅读要求、WebRTC 与 relay/transceiver 架构 | 作者描述的连接、路由、状态粘性及媒体到内部服务的架构考量 | 单一供应商公开架构，不代表普遍最优方案；规模、延迟与容量结果不可外推 |
| [FD-VAD: Semantic Endpoint Detection for Streaming Full-Duplex Speech](https://arxiv.org/abs/2609.35791) | Puneet Mathur、Dinesh Manocha；arXiv 预印本，2026-09-16；阅读摘要、引言、TurnBench dev 表及延迟比较 | 因果音频 Continue/Stop 语义端点方案；作者在指定数据与 FP≤0.10 条件下报告的 recall/延迟 | 预印本及其数据、模型、benchmark 条件；不能代表通用 VAD/生产排名，阈值不同结果会变 |
| [Beyond Fresh Starts: Stateful Inference for Streaming ASR in Conversational Voice Agents](https://arxiv.org/abs/2608.22101) | Sameep Chattopadhyay、Alexander Erdmann、Mari Ostendorf；arXiv 预印本，2026-08-22；阅读摘要、状态策略和 CallHome/Switchboard WER 表 | 长静音、短 backchannel、重置/保留/回滚状态及两种指定模型/语料下作者报告的 WER | 不支持其他模型、语言、服务或数据分布的效果；不可把一种状态策略直接视为产品默认值 |
| [InteractionBench: Measuring Timing, Task Accuracy, Whisper and Volume, and Grounding in Real-Time Voice Systems](https://arxiv.org/abs/2611.02430) | arXiv v1，2026-11-02；阅读 benchmark、evaluation harness、results、discussion 与 limitations | 七系统、13 场景、多维指标、统一录制输入与作者报告的运行数量；具体评估协议的混杂项 | 预印本、不同 system driver/指令/注入时间、代理网络延迟和有限项目数；不形成生产排名或普遍 SLA |
| [SPEARBench: A Benchmark for Naturalness Evaluation in Streaming Speech-to-Speech Language Models](https://arxiv.org/abs/2607.05365) | Thomas Thebaud 等；arXiv 预印本，2026-07-06；本轮阅读摘要和引言 | 作者提出的语音自然度评测维度及其与纯信号/ASR指标的不同 | 本轮未复核完整方法、样本及数据；不引用具体结果或泛化主张 |
| [CS224G 2026 Lecture 17 — Workshop: Building and Scaling Realtime Voice AI Apps](https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%2017%20-%20Workshop%20Building%20and%20Scaling%20Realtime%20Voice%20AI%20Apps.pdf) | Stanford CS224G 2026 课程工作坊讲义；2026-12-01 查阅；阅读级联/原生比较、会话 token、media/data channels、tool、state/reconnection、barge-in 与指标 | 一份 45 分钟实践课如何把实时语音概念组织到连接、信任、工具、恢复、成本和交互控制 | 教学组织材料，不证明固定延迟、所谓“人类感”阈值、原生方案普遍更快/自然或 WebRTC 自动解决所有音频问题 |

## 本章精修采用的官方接口复核

2026-12-01 再次核对当前公开文档，正文中的具体合同以查阅时页面为准：

- OpenAI Realtime 会话文档明确区分 WebRTC/SIP 与 WebSocket 的播放责任：前者由服务端管理输出缓冲并截断未播放音频；后者由客户端先停播、记录实际播放毫秒数，再提交截断事件。取消完成事件是异步观察信号，不应成为客户端停止扬声器的前置条件。
- OpenAI VAD 文档区分静音分段的 server VAD 与根据语句完成度判断轮次的 semantic VAD，并将等待/积极程度作为产品配置。本文只用它说明端点设计存在不同信号与取舍，不把厂商配置推广为通用阈值。
- Google Gemini Live 文档区分 generation_complete 与 turn_complete，并指出输入转写事件独立于模型轮次，不保证有序对应。本文据此要求应用按 API 合同推进事件状态，不从“生成完成”推断“用户已听完”。

来源仍仅支持各自当前产品公开合同；系统通用原则来自事件与状态边界的工程归纳，具体延迟和识别表现须由目标设备、网络和任务上的回放验证。
