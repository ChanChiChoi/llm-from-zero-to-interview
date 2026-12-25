# 第十五册第九章语音与音频实战讲解证据

核验日期：2026-12-02。

本记录保存本轮核对的技术来源和适用边界。章节中的“打开走廊灯”语音请求、采样数、延迟值和编辑距离均为讲解用构造输入，不是模型测试结果。

## 本轮核验

| 来源 | 核验事实 | 可用于正文的工程判断 | 证据边界 |
| --- | --- | --- | --- |
| [InteractionBench v1](https://arxiv.org/abs/2611.02430v1) | 论文使用同一批录制的用户音频和共同 harness，评估对话时机、口语任务正确、耳语/音量控制和长对话 groundedness；含 13 个场景、每系统 221 个条目，报告 1,519 次 graded runs，并注明部分系统有缺项。 | 实时语音系统要在同一输入和客户端时间线上同时评任务结果与轮次时机；同一 benchmark 内的端点定义和失败分母应逐项检查。 | 使用合成英语、场景数量有限，系统提示不完全相同；hosted timing 含网络，judge 与部分被评系统同属模型家族。论文结果不等于客户网络 SLA、语言覆盖或安全结论。 |
| [Qwen3-ASR Technical Report v2](https://arxiv.org/abs/2601.21337v2) | 报告描述基于 Fbank 的 encoder-decoder、8 倍声学帧下采样、动态 1–8 秒 attention window，并将 streaming 与 offline 作为特定实现路径。作者报告的 TTFT 和吞吐绑定 checkpoint、硬件、并发和计时端点。 | 流式能力由窗口、chunk、状态缓存、lookahead 和解码共同组成；模型名称或 encoder-decoder 结构不足以判断客户端首音/首字延迟。 | 结构和性能仅支持报告中的模型与 recipe；模型 TTFT 不等于客户端 TTFA。 |
| [Qwen3.5-Omni Technical Report v2](https://arxiv.org/abs/2604.15804v2) | 报告提出 ARIA，以单调受限的文本/语音单元交织，动态对齐文本和语音 token，以处理两种 tokenizer 的编码效率差异；报告分别定义文本 TTFT、音频首 chunk 和可播放首包时钟。 | 输出流对齐和 full-duplex 是不同问题：对齐控制系统如何组织文本/语音输出；full-duplex 还要求播放期间继续接收和处理用户输入。 | ARIA 的机制和效果是该模型报告中的设计与结果，不能推成所有 TTS 都有同一根因或收益，也不能把服务器首包当作客户端首音。 |

## 复用的技术事实

波形、STFT/log-mel、CTC/RNN-T、codec、FAD/MUSHRA、语音克隆授权、第三方音频注入及长篇/场景级评估，见 [语音识别、音频生成与实时对话来源](../跨册专题/综合研究/speech-recognition-generation-and-realtime-2026.md) 和 [实时语音系统交互评测来源](../book-11-system-design-interview/realtime-voice-evaluation-2026.md)。这些记录分别核对了论文、标准、固定版本接口及其测量口径。

本轮网页检索用词包括 `InteractionBench real-time voice systems arxiv 2611.02430`、`Qwen3-ASR technical report streaming inference 2601.21337`、`Qwen3.5-Omni ARIA streaming speech 2604.15804` 和 `AudioHijack audio injection 2604.14604`。未根据搜索摘要推断未公开的训练配方或服务 SLA；章节的工程例子仅用于复算，不代表实测。

## 正文使用范围

以上来源支持把一个实时语音请求拆为信号输入、文本/意图、授权/执行、语音输出和客户端时钟；它们不支持用单一 WER、首 token 或总体 benchmark 分数替代任务正确、用户端首音、打断恢复、说话人授权与高风险命令验收。
