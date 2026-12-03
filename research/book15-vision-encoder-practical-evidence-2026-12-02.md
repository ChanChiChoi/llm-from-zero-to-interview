# 第十五册第三章：Vision Encoder 的实战讲解证据

访问日期：2026-12-02。本文记录本轮正文使用的机制来源、实现边界和教学来源；论文或文档中的公开结果不等于本地复现，也不证明任意 VLM 的 OCR、grounding 或线上质量。

## 视觉主干与特征

- [ResNet 原论文](https://arxiv.org/abs/1512.03385)：支持残差学习及其论文中的视觉分类实验；不能据此推断某个当前视觉塔的局部文档能力。
- [ViT 原论文](https://arxiv.org/abs/2010.11929)：支持把图像切成 patch、映射为向量并交给 Transformer 的论文路线；论文配置不是所有 ViT 的统一接口。
- [Swin Transformer](https://arxiv.org/abs/2103.14030)：支持层级窗口注意力的具体架构；不能简化成“高分辨率必然更省”。
- [CLIP 原论文](https://arxiv.org/abs/2103.00020)：支持图文对比预训练与共享表示空间的论文结论；图文检索表示不等于细粒度 OCR 或像素级定位。
- [SigLIP 原论文](https://arxiv.org/abs/2303.15343)：支持该论文的 sigmoid 图文匹配目标与实验设置；不代表所有图文训练都使用逐对 sigmoid 损失。
- [MAE 原论文](https://arxiv.org/abs/2111.06377)：支持掩码图像重建预训练路线；视觉重建目标本身不建立语言对齐。
- [DINOv3 论文 v1](https://arxiv.org/abs/2508.10104v1)：支持论文所述 dense features、Gram anchoring、高分辨率适配及文本对齐路线；其训练和质量结论绑定论文模型与协议。
- [Qwen3-VL 技术报告 v2](https://arxiv.org/abs/2511.21631v2)：支持该报告中的 patch 合并与 DeepStack 多层特征设计；这是模型特定实现。

## 可复核的实现和处理边界

- [OpenAI CLIP `model.py`](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py) 与 [`clip.py`](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/clip.py)：固定 commit 的 ViT 分支可核对 patch 投影、位置表和中心裁剪预处理；不能推广到仓库中其他分支或新模型。
- [PyTorch 2.15 `Conv2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html)：核对输出空间尺寸与 kernel、stride、padding、dilation 的关系；公式是接口语义，不是某个模型的完整尺寸配置。
- [PyTorch 2.15 scaled dot product attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)：核对 attention 接口及后端实现选择；逻辑 score 数量不等于完整矩阵必定物化。
- [Transformers Image Processors](https://huggingface.co/docs/transformers/image_processors) 与 [CLIPImageProcessor](https://huggingface.co/docs/transformers/model_doc/clip)：动态文档，访问日期 2026-12-02；支持说明 resize、crop、rescale、normalize、padding 等 processor 字段需按版本记录。
- [Transformers Qwen2-VL 文档](https://huggingface.co/docs/transformers/en/model_doc/qwen2_vl)：动态文档，访问日期 2026-12-02；用于核对该模型 processor 的像素范围、patch 与 merge 配置入口，不代表所有模型共享这些参数。
- [PaddleX 3.4 OCR pipeline](https://paddlepaddle.github.io/PaddleX/3.4/en/pipeline_usage/tutorials/ocr_pipelines/OCR.html)：版本化官方文档，访问日期 2026-12-02；区分文档预处理、文本检测与文本识别，可用于组织故障排查，不能据此保证特定业务数据准确率。
- [LLaVA 原论文](https://arxiv.org/abs/2304.08485)：支持该论文的线性 projector 与训练阶段；具体 recipe 不应推广成通用 VLM 规定。

## 教学边界

patch 网格、卷积输出尺寸、注意力逻辑元素数和 token 账本属于可复算的教学示例。有关文档 OCR、坐标映射和高分辨率收益的判断必须在目标处理器、模型 revision、数据切片和硬件上单独验证。
