# 第十五册第六章：Diffusion 机制与工程证据

研究日期：2026-12-02。主题包括离散加噪与闭式采样、反向分布、输出参数化、连续 score/SDE、采样器与配置、条件引导、latent/DiT 成本，以及相邻的少步生成路线。本文件只记录可核验的技术主张、来源和支持边界；公开论文结果绑定原模型、数据、计算预算和评估协议。

## DDPM 与反向方差

- Ho et al., [Denoising Diffusion Probabilistic Models v2](https://arxiv.org/abs/2006.11239v2)：定义离散高斯前向链，给出从 `x_0` 直接构造任意 `x_t` 的闭式分布，并研究噪声预测简化目标。闭式边缘分布使训练可随机抽取时间步，不要求逐步模拟完整前向链；论文不意味着所有扩散实现采用相同目标权重。
- Nichol and Dhariwal, [Improved Denoising Diffusion Probabilistic Models v1](https://arxiv.org/abs/2102.09672v1)：研究学习反向方差与混合训练目标；少步质量结果属于论文中的图像模型和采样评估设置，不能直接推为任意 checkpoint 都可减少约十倍调用。
- Song et al., [Denoising Diffusion Implicit Models v4](https://arxiv.org/abs/2010.02502v4)：研究与 DDPM 训练分布相容的非马尔可夫采样路径，可在所设条件下采用确定性路径或更稀疏时间步；步数减少后的质量和随机性需在目标模型上重新比较。

## Score、连续时间与数值采样

- Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations v2](https://arxiv.org/abs/2011.13456v2)：给出连续前向 SDE、使用时间相关 score 的反向 SDE，以及在理想条件下具有相同边缘分布的 probability-flow ODE。实际数值结果仍受 score 误差、离散网格、积分方向和 solver 约定影响。
- Lu et al., [DPM-Solver v3](https://arxiv.org/abs/2206.00927v3)：把扩散 ODE 结构用于少函数评估采样；原论文报告的 CIFAR-10 数字与加速比绑定其模型和评估设置，不能当成通用速度保证。
- Karras et al., [Elucidating the Design Space of Diffusion-Based Generative Models v2](https://arxiv.org/abs/2206.00364v2)：将采样、训练和网络预条件等设计选择拆开分析。该框架适合辨认可变因素，但并不意味着任意组合和任意 checkpoint 都兼容。
- Hugging Face Diffusers [Schedulers v0.42.1](https://huggingface.co/docs/diffusers/v0.42.1/using-diffusers/schedulers)：访问日期 2026-12-02；main 文档标示稳定版为 v0.42.1。说明从 checkpoint 默认 scheduler 开始、用 `from_config` 复用配置，并明确替换仍须兼容；自定义 `timesteps`/`sigmas` 只对支持它们的 scheduler/pipeline 可用。该文档还把 Flow Matching checkpoint 的默认 scheduler 与传统 DDPM 家族区分开。

## 预测目标、时间步权重与端点

- Hang et al., [Efficient Diffusion Training via Min-SNR Weighting Strategy v3](https://arxiv.org/abs/2303.09556v3)：提出按 SNR 截断加权的训练策略，并给出与 `x_0`、epsilon、v 等不同参数化匹配的权重。权重依目标定义；应连同参数化、归一化和时间采样方式记录，不能只复制一个权重公式。
- Lin et al., [Common Diffusion Noise Schedules and Sample Steps are Flawed v4](https://arxiv.org/abs/2305.08891v4)：对所分析 schedule 指出非零终端 SNR 与训练/生成边界不一致，并提出零终端 SNR、v prediction、从末端时间步采样及 guidance rescale 等配套修改。论文对 Stable Diffusion 2.1 的系数属于其检查的具体配置，不是所有 checkpoint 的通用常数或可单独照搬的推理补丁。
- Diffusers [Schedulers v0.42.1](https://huggingface.co/docs/diffusers/v0.42.1/using-diffusers/schedulers)：文档展示需要 v-prediction 的模型及 `rescale_betas_zero_snr`、`timestep_spacing="trailing"` 等设置；实现入口不能证明目标 checkpoint 的训练合同与该设置匹配。

## 条件生成、架构与压缩空间

- Dhariwal and Nichol, [Diffusion Models Beat GANs on Image Synthesis v4](https://arxiv.org/abs/2105.05233v4)：支持额外分类器梯度引导的研究路线和其指定的 ImageNet 设置，不支持向任意任务外推质量提升。
- Ho and Salimans, [Classifier-Free Diffusion Guidance v1](https://arxiv.org/abs/2207.12598v1)：通过训练中条件丢弃，使模型提供条件和无条件估计，再组合两种预测以调节保真与多样性；论文的 `w` 与工程实现常见 `scale` 的基线偏移一位，核对公式比只看变量名可靠。
- Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models v2](https://arxiv.org/abs/2112.10752v2)：在 VAE 压缩表示中执行扩散以降低高分辨率像素空间的计算压力，并将条件接入 denoiser；空间元素比只能估算张量规模，不能代替完整模型的显存或延迟测量。
- Peebles and Xie, [Scalable Diffusion Models with Transformers v2](https://arxiv.org/abs/2212.09748v2)：研究将 Transformer denoiser 用于 class-conditional ImageNet 的扩展行为；结果不构成在所有任务或分辨率上替换 U-Net 的结论。
- Diffusers [Stable Diffusion pipeline source v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py)：固定源码快照，适合核对经典 pipeline 的 guidance scale 基线和 negative prompt 分支；不能外推到其他 pipeline 或版本。

## 蒸馏、一致性与向量场路线

- Salimans and Ho, [Progressive Distillation v2](https://arxiv.org/abs/2202.00512v2)：把较慢 teacher 的采样行为作为 student 监督，论文研究逐轮减少所需采样步数；需要额外训练，student 仍须按目标步数和任务评估。
- Song et al., [Consistency Models v2](https://arxiv.org/abs/2303.01469v2)：训练一致性函数，使同一概率流轨迹上的不同噪声状态映射到一致端点；其训练对象不等同于 DDPM 的 epsilon MSE。
- Lipman et al., [Flow Matching for Generative Modeling v2](https://arxiv.org/abs/2210.02747v2)：先选择从噪声到数据的概率路径，再回归该路径对应的速度场；可用扩散或非扩散路径。
- Liu et al., [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow v1](https://arxiv.org/abs/2209.03003v1)：研究特定 ODE 运输和迭代轨迹整流。Rectified Flow 与某些直线路径 Flow Matching 有联系，但不是所有 Flow Matching 的同义词；少步生成结果绑定对应实验。

上述来源用于解释机制、接口或特定论文配方。它们都不能单独证明目标产品的图片质量、文字可读率、prompt 遵循、端到端成本或发布安全；这些需要固定模型、提示词、初始噪声、scheduler、步数、硬件和评估口径后实测。
