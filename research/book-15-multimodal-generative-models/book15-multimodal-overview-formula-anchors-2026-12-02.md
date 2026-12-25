# 多模态总览中的表示与算例边界

## 1. 图文对齐与零样本迁移

- **来源与版本：** Radford 等，《Learning Transferable Visual Models From Natural Language Supervision》，arXiv:2103.00020，v1，2021-02-26。[论文](https://arxiv.org/abs/2103.00020)
- **证据：** 论文以图文配对识别作为预训练任务，并报告了用自然语言类别描述进行零样本迁移的实验。
- **边界：** 该证据支持共同嵌入空间和迁移路线，不足以证明全局向量能处理细粒度空间关系、OCR 或多步推理；论文的实验也不能直接代表当前任一线上服务。

## 2. 视觉编码器与语言主干的接口

- **来源与版本：** Liu 等，《Visual Instruction Tuning》，arXiv:2304.08485，v2，2023-12-11。[论文](https://arxiv.org/abs/2304.08485)
- **证据：** LLaVA 的公开论文描述了连接视觉编码器与 LLM 的视觉指令模型，并使用视觉语言指令数据进行训练。
- **边界：** 这说明一种可行的视觉接入方式，不构成所有视觉语言模型都使用同一线性连接器的证据。

## 3. 图像 patch 表示

- **来源与版本：** Dosovitskiy 等，《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》，arXiv:2010.11929，v2，2021-06-03。[论文](https://arxiv.org/abs/2010.11929)
- **证据：** 论文研究把图像切成 patch 序列后交给 Transformer 处理的 Vision Transformer 路线。
- **边界：** 该工作支持 patch 序列作为图像表示的一种机制；实际视觉编码器还可能改变分辨率、裁剪、合并 token 或使用其他结构。

## 4. DDPM 前向加噪

- **来源与版本：** Ho、Jain、Abbeel，《Denoising Diffusion Probabilistic Models》，arXiv:2006.11239，v2，2020-12-16，第二节式（4）与第三节式（9）。[论文 HTML](https://arxiv.org/html/2006.11239)
- **证据：** 论文给出任意时间步的闭式边缘分布，并用重参数化写成干净样本与高斯噪声的加权和。
- **边界：** 本章标量代入只解释两项如何按系数混合；真实样本是张量，采样器、网络预测目标和实现细节会影响完整生成过程。

## 5. 统一交互与模态专用模块可以共存

- **来源与版本：** Qwen Team，《Qwen3.5-Omni Technical Report》，arXiv:2604.15804，v2，2026-04-21。[报告 HTML](https://arxiv.org/html/2604.15804)
- **证据：** 报告把 Qwen3.5-Omni 描述为统一的全模态交互系统，同时列出 AuT 音频编码器、视觉编码器、Thinker、Talker、MTP 与流式 Code2Wav 解码器，并介绍 ARIA 对文本和语音 token 的组织方式。
- **边界：** 这能支持“统一的跨模态交互与模态专用编码器可以并存”这一例子；单个技术报告不能代表所有模型架构。报告中的性能与延迟数字属于作者报告的实验设置，不能脱离版本、硬件和计时口径横向外推。
