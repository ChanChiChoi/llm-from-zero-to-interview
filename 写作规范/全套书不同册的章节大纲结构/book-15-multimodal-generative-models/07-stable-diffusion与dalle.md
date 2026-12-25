# 第 7 章 Stable Diffusion 与 DALL·E——把扩散公式组织成文生图系统

上一章讲了怎样给样本加噪、训练 denoiser 预测目标，以及 scheduler 怎样把状态逐步更新。

## 7.0 研究对象、资料与边界

### 7.0.1 本章研究的是系统契约
一个文生图系统不只是一个 denoiser。它至少包含：

### 7.0.2 资料层级
产品名称只能作为检索入口，不能作为架构证据。若一个系统没有公开其 text encoder、denoiser、VAE 或 scheduler，书稿只能说明公开可验证的部分，并把其余部分标成未知。

### 7.0.3 初学者和专家的两种地图
先看一条具体请求：“横向水彩海报，红色机器人在花园里读书，黄色小屋在右侧，标题写‘周末阅读’。

### 7.0.4 本章不做的承诺
本章不会声称某个产品在所有 prompt、语言、分辨率和安全场景下都可靠，也不会把公开论文的实验分数写成当前服务的保证。

## 7.1 文生图系统到底要完成什么

### 7.1.1 条件分布与系统输出
对“红色机器人读书”这条 prompt，系统可能生成不同的姿势、花园和光线；

### 7.1.2 生成成功不是“画面好看”一个事件
一个业务任务可能同时要求：

### 7.1.3 Stable Diffusion 只是一个系统家族名称
“Stable Diffusion”在不同版本、社区 checkpoint 和 pipeline 中可能对应不同：

## 7.2 Stable Diffusion 类系统的模块责任

### 7.2.1 总体数据流
训练时可以抽象为：

### 7.2.2 VAE encoder 和 decoder
先看一张 $512\times512$ RGB 输入。

### 7.2.3 latent scaling 是接口的一部分
VAE 给出的 latent 还要按 checkpoint 约定缩放后才能送入 denoiser。

### 7.2.4 Text encoder 的责任
prompt 先经过 tokenizer，再经过 text encoder：

### 7.2.5 Denoiser 的责任
在海报采样的某一步，denoiser 输入当前 noisy latent、时间步和 text hidden states。

### 7.2.6 Scheduler 的责任
scheduler 接过 denoiser 的预测后，结合当前 latent 和时间步，算出下一状态。

## 7.3 Latent 空间的成本与形状

### 7.3.1 空间 cell 的压缩比
先用海报尺寸估一个比例：若输出为 $512\times512$，VAE 在高、宽方向各压缩 $8$ 倍，latent 网格就是 $64\times64=4{,}096$ 个位置，像素网格则有 $262{,}144$ 个位置，空间位置约为原来的 $1/64$。

### 7.3.2 具体形状例子
以 $B=1$、$H=W=512$、$f=8$、$Cz=4$ 为例：

### 7.3.3 分辨率不整除的处理
若 $H/f$ 或 $W/f$ 不是整数，系统可能：

## 7.4 Text condition 与 cross-attention

### 7.4.1 文本 token 如何进入 denoiser
对“红色机器人在花园里读书”这条条件，每个去噪步里，latent 的图像特征会从文本特征中取用与当前状态有关的信息：latent 特征形成 query，文本 token 的特征形成 key 和 value；

### 7.4.2 cross-attention 不是词到像素的硬对齐
“模型在生成汽车区域时 attend 到 car”是有用的直觉，但不是严格的可解释保证。

### 7.4.3 长 prompt、截断和权重
prompt 经过 tokenizer 后会有最大长度。

## 7.5 Prompt、negative prompt 与 CFG

### 7.5.1 Prompt 是条件，不是程序
同一条海报请求可以把对象、属性、关系、风格和构图写清楚，例如：

### 7.5.2 Negative prompt 的真实边界
negative prompt 常被作为负条件 $c{\mathrm{neg}}$ 输入 CFG。

### 7.5.3 CFG 的公式和成本
用一个标量看 CFG 怎样放大条件差异：假设负条件分支预测 $0.2$、正条件分支预测 $0.6$，guidance scale 为 $3$，合成结果是 $0.2+3(0.6-0.2)=1.4$。

### 7.5.4 guidance scale 的折中
s 较低时，样本可能更有多样性，但 prompt 遵循较弱；

## 7.6 Seed、scheduler 与实验可复现

### 7.6.1 seed 控制的是什么
可以把同一条海报请求用固定 seed 跑两次；若模型、scheduler 和硬件等条件也相同，初始噪声通常相同，结果才有机会复现。

### 7.6.2 为什么相同 seed 仍可能改变
结果可能因为以下变化而不同：

### 7.6.3 scheduler 比较的实验矩阵
至少固定：

## 7.7 Image-to-Image、Inpainting 与 Outpainting

### 7.7.1 Image-to-Image
假设海报已经有了一张粗略草图：机器人和小屋位置基本正确，但颜色和背景还要重画。

### 7.7.2 Inpainting 的 mask 语义
继续编辑这张海报：设两个 latent 位置分别代表标题区和机器人区，$m=[1,0]$ 表示重绘标题位置、保留机器人位置。

### 7.7.3 Outpainting
Outpainting 把画布扩大，在新增区域生成内容，同时保持原区域的结构和风格。

## 7.8 ControlNet 与结构控制

### 7.8.1 ControlNet 解决什么问题
prompt 适合表达“画什么”，但很难精确表达一个姿态骨架、边缘轮廓或深度布局。

### 7.8.2 残差注入的抽象
假设基础 denoiser 某一层的特征是 $[0.2,0.8]$，结构控制分支根据草图给出残差 $[-0.2,0.4]$，控制强度取 $0.5$，加权后这一层得到 $[0.1,1.0]$。

### 7.8.3 结构条件的预处理契约
ControlNet 的条件图不是任意图片。要记录：

### 7.8.4 prompt 与 ControlNet 的责任分工
常见理解是：

## 7.9 LoRA 与个性化生成

### 7.9.1 LoRA 的参数化
看一个投影矩阵的参数量：若基础权重是 $4096\times4096$，完整矩阵有 $16{,}777{,}216$ 个参数。

### 7.9.2 为什么个性化便宜
LoRA 不需要复制和更新全部 base model 参数，通常降低：

### 7.9.3 过拟合和身份风险
个性化数据过少或重复过高时，LoRA 可能：

## 7.10 DALL·E 路线与 Stable Diffusion 的比较

### 7.10.1 早期 DALL·E：离散 image token 自回归
先看一个只有三个图像 token 的教学序列：模型根据文字先生成 $y1$，再看文字和 $y1$ 生成 $y2$，最后看文字及前两个 token 生成 $y3$。

### 7.10.2 token 成本的手算
一个 $32\times32$ 的离散图像 token 网格已经有 $1{,}024$ 个图像 token；

### 7.10.3 DALL·E 2：CLIP image latent prior 与 decoder
DALL·E 2 把“理解文字应该对应什么图像表示”和“根据该表示画出像素”分成两段。

### 7.10.4 产品名称不能替代公开结构
对于后续 DALL·E 产品或闭源文生图服务，公开名称不能自动证明其内部是早期自回归路线、DALL·E 2 的 prior-decoder 路线、latent diffusion、DiT、flow matching，还是混合架构。

### 7.10.5 两类路线的工程比较
不存在不带任务条件的绝对优劣。若目标是统一多模态 token 建模，自回归路线有吸引力；

## 7.11 文生图评估：不要用一个分数代表一切

### 7.11.1 评估维度
一套可用的评估至少分为：

### 7.11.2 FID 的适用边界
先看一维特征的玩具比较：真实集合的均值为 $\mur=1$、生成集合的均值为 $\mug=2$，方差分别为 $\Sigmar=4$、$\Sigmag=1$。

### 7.11.3 CLIPScore 与语义对齐
CLIPScore 原论文研究的是图像描述评估；在文生图中把图像和 prompt embedding 的相似度用作参考无关的语义对齐代理时，应把它看成迁移来的切片信号，而非已经覆盖整体文生图质量的指标。

### 7.11.4 组合关系与 prompt benchmark
复杂 prompt 应拆成可核验的 claims，例如检查机器人颜色、手里是否有书、小屋是否在右侧，以及标题是否出现在顶部：

### 7.11.5 文字专项评估
文生图中的文字需要独立测量：

### 7.11.6 编辑任务的保持率
image-to-image、inpainting 和 outpainting 要同时看：

### 7.11.7 人工评估与单位成本
人工评估要固定 rubric、样本、随机化和盲测条件，至少区分质量、遵循、关系、文字、安全和偏好。

## 7.12 安全、版权与 provenance

### 7.12.1 内容安全是独立系统层
diffusion 数学只描述如何采样，不自动解决：

### 7.12.2 风格模仿与身份问题
“某艺术家风格”既涉及模型能力，也涉及数据、许可和产品政策。

### 7.12.3 Provenance 不等于质量证明
水印、metadata 或生成标记可以帮助追踪来源，但它们不能证明图片内容真实，也不能证明没有被后处理。

## 7.13 贯穿案例：一张可控的机器人海报

### 7.13.1 业务请求
用户希望生成：

### 7.13.2 选择 pipeline
一种合理的系统设计是：

### 7.13.3 形状和成本
把这张海报输出设为 $768\times512$，VAE 每个空间方向压缩 $8$ 倍、latent 有 $4$ 个通道，batch 为 $1$。

### 7.13.4 失败诊断
如果机器人和小屋都出现，但标题乱码，优先检查文字专项生成和 inpainting；

### 7.13.5 评估记录
每次实验至少保存：

## 7.14 最小可运行 pipeline 审计
下面的程序只使用 Python 标准库，不生成图片。

## 7.15 练习：从组件到系统判断
1. 画出 Stable Diffusion 类系统的训练和推理数据流，并标明 VAE、text encoder、denoiser 和 scheduler 的责任。

## 7.16 资料入口与证据边界
1. Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models v2：<https://arxiv.org/abs/2112.10752v2。

## 7.17 本章回顾
Stable Diffusion 类系统的核心不是一个神秘的“文生图网络”，而是一组模块契约：

## 本章面试题
8 道题，每题含问题与回答要点；覆盖机制/手算、架构/形状/数据、失败定位、评估/安全与方案边界。
