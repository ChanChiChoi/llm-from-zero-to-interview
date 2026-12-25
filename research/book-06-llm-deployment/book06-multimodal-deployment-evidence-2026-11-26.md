# 第六册第十章：多模态部署证据核对

核对日期：2026-11-26

本记录只保存技术事实与来源边界；章节审阅和修改记录见 `progress/book-06-llm-deployment/book-06-chapter-10-review-2026-11-26.md`。

## 当前框架与 API 文档

- [vLLM Multimodal Inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)：当前文档说明视频 token pruning 在 vision encoder 之后执行；`video-pruning-rate` 是被剪除的视频 token 比例。EVS 根据相邻帧时间相似度删除 token，VidCom2 按视频/帧特征中心评分并给独特帧保留更多预算；EVS 要求模型实现对应 pruning 接口，VidCom2 当前仅支持 Qwen3-VL，变长保留长度会关闭 encoder CUDA graphs。文档也说明 PyAV 与 TorchCodec 的音频解码并发差异：PyAV 的逐帧 Python 调用会争用 GIL，TorchCodec 在单次调用期间释放 GIL；`auto` 的可用后端随构建平台和 FFmpeg 安装情况变化。
- [vLLM Security](https://docs.vllm.ai/en/latest/usage/security/)：当前远程下载默认限制为单响应 256 MB、单请求合计 256 MB；图像最多 178,956,970 像素；音频文件最大 25 MB、解码时长 600 秒、音频 PCM 分配 256 MiB；单请求解码图像/视频/音频数据约 683 MiB。文档建议为媒体 URL 设置域名 allowlist，并可关闭重定向以降低 SSRF 风险。这些是可配置框架默认值，不能直接视为所有服务的业务上限。
- [OpenAI Images and Vision](https://developers.openai.com/api/docs/guides/images-vision)：`detail`、尺寸上限、patch budget 与 billable token 取决于模型/API 版本；部分模型使用 32×32 patch，文档另给 30,000 patch 请求上限。供应商计费 token 规则不等同于本地 VLM 的 processor 长度或显存成本。
- [NVIDIA Riva ASR Pipeline Configuration](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/public/asr/asr-pipeline-configuration.html)：当前 Conformer 示例中低延迟配置可用 chunk=0.16 s、padding=1.92 s，高吞吐配置可用 chunk=0.8 s、padding=1.6 s。Riva 文档定义每块输入时长为 `chunk + 2 × padding`，增大 chunk/padding 可带来更多上下文、通常有助于准确率，但 padding 会降低最大并发流数。具体收益绑定模型、音频和部署配置。

## 研究报告与评测边界

- [Qwen3-Omni Technical Report](https://arxiv.org/abs/2509.17765)：报告 Thinker–Talker、多码本语音 token 与流式音频输出；234 ms 是作者在冷启动设定下给出的理论 end-to-end first-packet latency，不等同于真实网络中的服务 TTFA。
- [Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804)：作者将流式语音稳定性与文本/语音 tokenizer 编码效率差异联系起来，并介绍 ARIA 动态对齐文本和语音单元；这是该模型报告的设计动机与结果，不是所有 TTS 系统的通用解释。
- [EVS](https://arxiv.org/abs/2510.14624)：推理时删除相邻帧中时间静态的 patch；论文报告最高 4× LLM TTFT 改善并称准确率损失较小，结果依赖其模型与视频任务。
- [VidCom2](https://arxiv.org/abs/2505.14454)：按帧视觉独特性调整 token 压缩强度；论文在 LLaVA-OneVision 上报告保留 25% visual tokens 时达到 99.6% 原性能、LLM generation latency 降低 70.8%。这些数字不应外推为其他模型或视频任务的质量保证。
- [vLLM-Omni Technical Report](https://arxiv.org/abs/2610.09307)：报告 async-chunk 跨阶段流式 handoff。Qwen3-Omni Fixed-Len-2500/900、2×H100、并发 32 时，作者报告 mean TTFT 507.8 ms vs 3420.1 ms、mean E2EL 72.63 s vs 136.62 s、RTF 0.630 vs 0.927（async-chunk vs no-async）。另一个 CustomVoice 测量中，C=8 吞吐为 111.6 vs 81.1 audio-s/s，C=1 median TTFP 为 15.3 vs 21.5 ms；这是单 GPU 融合 profile 与双 GPU 默认 profile 的特定对照，不能推出融合总是更快。
- [Video-MME-v2](https://arxiv.org/abs/2604.05015)：提出递进任务层级与组级非线性评估；作者报告 12 位 annotator、50 位独立 reviewer、最多 5 轮质检。这个 benchmark 的评分定义不是目标业务的事件召回和时间戳准确率。
- [Image-based Prompt Injection](https://arxiv.org/abs/2603.03637)：在 COCO、GPT-4 Turbo 和 12 种策略的受控评测中，最隐蔽配置的攻击成功率最高 64%。该数字绑定论文设置，不是当前多模态产品的通用攻击率。
