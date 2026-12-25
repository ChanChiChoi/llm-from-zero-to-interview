# 第十五册第四章：VLM 架构与连接器的实战讲解证据

访问日期：2026-12-02。本文把各来源能支持的事实与不能推出的产品结论分开；正文中的合同页数字、shape 和成本表均标为教学假设，未作为模型测量。

## 论文与模型特定架构

- [LLaVA](https://arxiv.org/abs/2304.08485)：支持其视觉特征经可训练 projector 接到语言模型，以及论文采用的分阶段训练路线；不证明所有 prefix VLM 都使用相同配置。
- [Flamingo](https://arxiv.org/abs/2204.14198)：支持论文中的 Perceiver Resampler、64 个 latent 的实现例子和 gated cross-attention 路线；这些数字和训练设计绑定 Flamingo。
- [BLIP-2](https://arxiv.org/abs/2301.12597)：支持 Q-Former 可学习 query、两阶段训练，以及论文报告的 `257×1024` 视觉特征到 `32×768` query 输出示例；位置缩减不等于端到端计算或延迟同比缩减。
- [Perceiver IO](https://arxiv.org/abs/2107.14795)：支持 latent bottleneck 架构背景；具体 VLM 接口应以对应模型论文或实现为准。
- [CLIP](https://arxiv.org/abs/2103.00020)：支持图文双塔对齐和检索路线，可用于区分检索编码与条件生成；不证明定位或文档 OCR 能力。
- [Qwen3-VL 技术报告 v2](https://arxiv.org/abs/2511.21631v2)：支持该模型报告中的视觉特征合并和多层注入实例；不能泛化为所有 connector 的默认结构。
- [LoRA](https://arxiv.org/abs/2106.09685)：支持低秩适配方法及论文实验；不能直接预测任意多模态任务效果或目标硬件成本。

## 模板、媒体绑定与运行时

- [Transformers 多模态 chat template](https://huggingface.co/docs/transformers/chat_templating_multimodal) 与[多模态模板编写说明](https://huggingface.co/docs/transformers/chat_templating_writing)：动态文档，访问日期 2026-12-02；用于核对消息内容、processor 处理和模型专用媒体标记的边界。
- [Transformers image-text-to-text 指南](https://huggingface.co/docs/transformers/tasks/image_text_to_text)：动态文档，访问日期 2026-12-02；用于说明其示例中的媒体处理和多轮缓存模式，具体模型与 serving runtime 仍需按版本核实。
- [vLLM Multi-Modal Data Processing v0.13.0](https://docs.vllm.ai/en/v0.13.0/design/mm_processing/)：版本化文档，访问日期 2026-12-02；支持 prompt placeholder 与多模态输入特征映射的设计说明，不保证其他版本行为相同。

## 教学和评估来源

- Nipun Batra，[From CLIP to Vision-Language Models 课程讲义](https://nipunbatra.github.io/attention/from-clip-to-vlm/from-clip-to-vlm.pdf)：访问日期 2026-12-02；用 patch 行、向量宽度和 projector 逐步讲解视觉特征接入 decoder，作为教学组织参考，不作为跨模型事实来源。
- M. Seyfi，[connector 课程笔记](https://mseyfi.github.io/llm-vlm/vision/connectors-projector-q-former-perceiver-resampler-pixel.html)：访问日期 2026-12-02；按 shape 比较 projector、Q-Former 和 resampler，并提出 token、KV cache、压缩与训练的工程问题；具体模型数字回查论文或配置。
- [HallusionBench](https://arxiv.org/abs/2310.14566)：支持在其协议中使用编辑图、遮挡和无图对照研究视觉上下文依赖；不能单独证明生产系统的因果根因或业务准确率。
- OWASP [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)：访问日期 2026-12-02；将图像、音频、视频和文档纳入潜在提示注入输入讨论。它是威胁建模来源，不是某应用通过安全评估的证明。

## 教学算例的限定

三页合同、每页 576 个视觉位置、64 个压缩位置、512 个文本 token、玩具注意力权重及 score cell 计数用于复算数据路径和预算。它们不是实测延迟、显存、OCR 准确率或架构优劣结论。目标系统应固定模型和 processor revision，在相同硬件、输入分辨率、batch 与成功任务定义下实测。
