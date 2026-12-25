# 第十五册第七章：文生图 pipeline 的机制、接口与教学支架

研究日期：2026-12-02。范围：Stable Diffusion 类 latent diffusion 的模块职责、图像编辑与结构控制、LoRA 注入位置、DALL·E 公开路线比较，以及适合初学者的 pipeline 解释路径。此记录保存外部技术事实与来源边界；书籍审阅和正文交接写入 `progress/`。

## 检索与筛选

- 平台：Hugging Face 官方文档、官方 Diffusers 发布页、Hugging Face Diffusion Course/官方工程博客、CompVis 开源配置、arXiv 原始论文；优先直接核对当前文档、论文或实现，不从产品名推内部结构。
- 检索词包括：`Stable Diffusion pipeline VAE text encoder denoiser scheduler components beginner`、`site:huggingface.co/docs/diffusers/v0.43.0 img2img ControlNet LoRA`、`Diffusers release v0.43.0`、`Stable Diffusion VAE scale_factor v1-inference`。
- 筛选结果：论文和固定配置用于机制及具体模型事实；版本化官方文档用于 API/配置行为；官方课程和工程教程用于发现解释顺序，不将教学材料当成学习效果研究。
- 既有研究复用边界：[`text-to-image-systems-control-and-evaluation-2026-11.md`](text-to-image-systems-control-and-evaluation-2026-11.md) 已记录 Latent Diffusion、SDXL、SD3、DALL·E 2、ControlNet、DreamBooth/LoRA、FID/CLIPScore/GenEval/T2I-CompBench 等原始来源及其边界；本轮没有用该文件代替新版本和讲法核验。

## 当前实现与公开配置

- **Diffusers v0.43.0 发布信息：** [官方 release 页面](https://github.com/huggingface/diffusers/releases)，发布页截至本次查询以 v0.43.0 为最新版本，发布日期显示为 2026-11-12。该版本继续扩展模型族与模块化 pipeline，并更新注意力后端、并行、LoRA 和 checkpoint 功能。它说明当前 Diffusers 已不只是早期 Stable Diffusion 的固定 U-Net 组合；版本发布说明不能代表所有模型共享一种架构。
- **当前 img2img 行为：** [Diffusers v0.43.0 img2img guide](https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/img2img) 说明 `strength` 与 `num_inference_steps` 联动，强度越高从输入图像加入的噪声越多，`1.0` 时输入图像基本被忽略。文档示例展示特定 pipeline 的步数映射；实际 scheduler 时间列表和参数行为仍须按 checkpoint/pipeline 复核。
- **当前 ControlNet 说明：** [Diffusers v0.43.0 ControlNet guide](https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/controlnet) 将结构条件图（边缘、深度或姿态）与文本 prompt 并行送入控制路径，以残差影响 denoiser；当前集成已覆盖多类主干，包括 Stable Diffusion 3、Flux 等。此文档是当前实现入口，不意味着论文中 ControlNet 的具体零卷积结构适用于每一个控制插件。
- **当前 inpainting mask 约定：** [Diffusers inpainting guide](https://huggingface.co/docs/diffusers/using-diffusers/inpaint) 将白色表示重绘、黑色表示保留。该页面为动态主分支文档，并指向当时最新稳定版；它只支持该文档接口的约定，其他 pipeline、预处理器或工具仍须检查 mask 语义。
- **当前 LoRA 加载边界：** [Diffusers v0.43.0 LoRA guide](https://huggingface.co/docs/diffusers/v0.43.0/en/tutorials/using_peft_for_inference) 区分 Stable Diffusion/SDXL 中的 `unet` 与 DiT 类模型中的 `transformer`，并说明 pipeline loader 可处理 denoiser 和 text encoder 的 LoRA。LoRA 是更新表示，实际可注入组件由模型结构与 adapter checkpoint 决定；“扩散 LoRA 都加在 U-Net”不成立。
- **具体缩放配置：** [CompVis Stable Diffusion v1 inference config](https://github.com/CompVis/stable-diffusion/blob/main/configs/stable-diffusion/v1-inference.yaml) 可见 `scale_factor: 0.18215`、4 个 latent channel、`conditioning_key: crossattn` 与冻结 CLIP 条件编码器。该路径是仓库当前分支上的 v1 配置；此数值只作为该配置示例，不推广为 SDXL、SD3 或任意 VAE 的通用常数。

## 教学与工程解释来源

- **模块化拆解再组装：** [Hugging Face Diffusion Course, Stable Diffusion pipeline components](https://huggingface.co/learn/diffusion-course/en/unit3/2) 先分别观察 VAE、text encoder、UNet 与 scheduler，再重组为 pipeline；课程还给出 512×512 图像编码到 latent、再解码的实际过程。它支持一种可用于本章的解释组织，但没有证明该组织对所有读者都提升学习效果。
- **整体数据流到组件加载：** [Hugging Face Stable Diffusion engineering tutorial](https://huggingface.co/blog/stable_diffusion) 展示 prompt 编码、latent 去噪、VAE 解码，并逐项列出模型组件；它是官方工程教程，适合发现从 pipeline 全貌进入组件的讲法。其发布时间较早，当前 API 行为不以此为准。
- **Image-to-image 控制变量：** v0.43.0 img2img 文档提供同一输入图、prompt 和 pipeline 改变 `strength` 的对照示例。可据此在正文将“保留输入结构—允许重绘幅度”作为具体追踪对象；图示属于文档所用模型与设置，不是跨 checkpoint 的效果保证。
- **结构控制的操作性检查：** v0.43.0 ControlNet 文档显式要求控制图 resize 到 pipeline 尺寸，并举出 canny/depth 等预处理。条件生成器版本、裁剪和空间对齐因此应作为排查字段；文档示例不能给出目标任务成功率。

## 技术主张与支持范围

- Latent diffusion、交叉注意力、早期 DALL·E 离散 image token 自回归、DALL·E 2 CLIP-image prior/decoder、ControlNet 零卷积和低秩更新的具体方法定义，沿用上文所列原始论文和已有研究记录；各自结论只在论文描述的模型与实验条件内成立。
- Stable Diffusion v1 的压缩形状、缩放和条件接口可引用固定仓库配置作案例，但必须标注 checkpoint 与配置，不能从通用形状公式推断任意 VAE 输出 shape。
- FID 与 CLIPScore 是指定特征/模型下的代理指标；对象数量、空间关系、文字、安全与编辑保持率仍需任务级检查。已有研究文件记录对应 benchmark 来源和未覆盖边界。
- 本轮没有下载或运行模型、没有比较图像结果、没有测算真实 GPU 显存/吞吐，也没有验证文章中的 Python 程序。所有算术案例仅作为明确标注的教学输入。
