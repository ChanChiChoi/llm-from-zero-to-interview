# 第六册多模态部署研究（2026-12-09）

## 核对到的当前工程边界

- OpenAI 图像输入文档将 `detail` 解释为模型预处理选择，支持值和缩放/patch 规则因模型而异；对 OCR 或坐标敏感任务，文档建议在模型支持时选择 `original`，并将返回坐标映射回原图。API 的 patch/token 规则不能直接外推到本地 VLM。
- vLLM 多模态文档说明，支持的模型可在 vision encoder 后剪除视频 token，以减少 prefill 和 KV Cache 使用，但可能损失准确率。当前文档将 EVS 列为默认剪枝方法；VidCom2 仅支持 Qwen3-VL；启用剪枝会关闭 encoder CUDA graphs，因为保留 token 数依赖输入数据。
- vLLM 安全文档当前列出的默认限制包括：单个远程媒体响应 256 MB、单请求下载合计 256 MB、解码图像约 179M 像素、单请求媒体解码合计约 683 MiB、单音频文件 25 MB、最长解码音频 600 秒、音频解码缓冲 256 MiB。`--allowed-media-domains` 与 `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` 可约束 URL 拉取，但仍需网络出口控制。以上均为框架可配置默认值，不代表特定业务的安全阈值。
- NVIDIA Riva ASR 文档给出低延迟流式配置示例 `chunk_size=0.16`、`padding_size=1.92`，以及高吞吐示例 `chunk_size=0.8`、`padding_size=1.6`。模型输入窗口按 `chunk + 2 × padding` 增长；较大的上下文可能改善识别，但 padding 会增大每次输入并降低支持的并发流数，须按具体模型和音频集压测。

## 来源与证据边界

1. [OpenAI Images and Vision Guide](https://developers.openai.com/api/docs/guides/images-vision)：官方动态 API 文档，访问于 2026-12-09。支持模型相关的图像 detail、resize、patch 预算和图像定位边界。
2. [vLLM Multimodal Inputs](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)：官方动态 serving 文档，访问于 2026-12-09。支持多模态输入接口、视频 token pruning 的位置与限制。
3. [vLLM Security](https://docs.vllm.ai/en/latest/usage/security/)：官方动态安全文档，访问于 2026-12-09。支持媒体下载、解码和音频默认上限，以及远程媒体 URL 的域名和重定向控制。
4. [NVIDIA Riva ASR Pipeline Configuration](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/public/asr/asr-pipeline-configuration.html)：官方动态产品文档，访问于 2026-12-09。支持 chunk/padding 的定义、示例配置及其延迟/准确率/并发折衷。

文档展示的值与 API/模型/runtime 版本绑定；部署时需重新核对目标版本，并通过实际输入、硬件和并发回放校准。处理器支持、token 预算和单请求资源上限不能替代端到端质量、权限与隐私验收。
