# 多模态媒体对齐研究证据

检索日期：2026-12-01。此记录支撑第九册第九章重写后的图文、语音、视频和对齐方法说明。仅记录原论文摘要或正式论文页支持的事实与边界；未运行模型、下载媒体或复现实验。

## 图文对齐：CLIP

- **来源：** Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” [arXiv 正式页面](https://arxiv.org/abs/2103.00020)。
- **阅读范围：** 摘要和版本元数据。
- **来源支持：** 论文以预测图片和 caption 对应关系作为预训练任务，使用从互联网收集的 4 亿图文对；作者在 30 多个视觉基准上评估 zero-shot transfer，并报告在若干任务上具有竞争力。
- **边界：** 研究中的数据来源、筛选和训练设置不是当前项目的数据许可或隐私方案。图文相似度是筛选信号，不是图像事实正确性的证明。

## 弱监督语音：Whisper

- **来源：** Radford et al., “Robust Speech Recognition via Large-Scale Weak Supervision,” [arXiv 正式页面](https://arxiv.org/abs/2212.04356)。
- **阅读范围：** 摘要和版本元数据。
- **来源支持：** 摘要报告其语音模型使用 680,000 小时多语言、多任务监督，并在标准基准上研究 zero-shot 泛化。
- **边界：** 数值和表现绑定论文的数据、模型和评测。大规模弱监督不意味着转录无需抽样核验，也不能说明各语言、口音和场景的覆盖相同。

## 固定训练流程比较数据筛选：DataComp

- **来源：** Gadre et al., “DataComp: In Search of the Next Generation of Multimodal Datasets,” [arXiv 正式页面](https://arxiv.org/abs/2304.14108)，NeurIPS 2023 Datasets and Benchmarks Track。
- **阅读范围：** 摘要和版本信息。
- **来源支持：** DataComp 发布 12.8B 图文候选池，要求参与者使用标准化 CLIP 训练代码训练筛选后的数据，并在 38 个下游测试集上评估；论文还在固定训练流程和算力下比较其基准方案。
- **边界：** 候选池、基准得分和筛选结果绑定该研究协议。工程上可借鉴控制训练和评估变量的比较方法，不应把某个阈值或数据比例当作通用答案。

## 视频多粒度对齐：HAVEN

- **来源：** Shi and Zhang, “HAVEN: Hierarchically Aligned Multimodal Benchmark for Unified Video Understanding,” [arXiv v1 页面](https://arxiv.org/abs/2605.19223v1)。
- **阅读范围：** 2026-05-19 发布的 v1 摘要与元数据。
- **来源支持：** 论文提出 frame、shot 和 video 三种粒度的多模态对齐 benchmark，并包括摘要、时间推理、grounding 和显著性排序等评估任务。
- **边界：** 这是 v1 预印本。其评估设计可以说明视频任务需要不同时间粒度，但不构成所有生产任务的标准 manifest 或验收门槛。

## 长视频时间标注：Kairos

- **来源：** Ming et al., “Kairos: A Dataset for Fine-Grained Video-Language Modeling over Space, Time, and Dynamics,” [arXiv v1 页面](https://arxiv.org/abs/2609.08755v1)。
- **阅读范围：** 2026-09-08 发布的 v1 摘要与元数据。
- **来源支持：** 作者介绍 10–30 分钟长视频上的时间细粒度标注，覆盖持续动作、实体出现及交互随视频变化的上下文。
- **边界：** 这是特定数据集的预印本描述；摘要不支持将其标注或质量设置直接外推到其他内容领域。正文将其作为保留时间上下文的研究实例，不引用其具体规模或测评数值。

## 使用记录

以上来源支持本章关于“图文相似度只能做候选筛选”“弱监督需要目标切片复核”“数据筛选要在固定训练与评测条件下比较”“视频需要保留帧、镜头和时间上下文”等有限论述。媒体授权、隐私、任务契约、样本字段和处理顺序属于项目工程要求，不由这些论文替代。

