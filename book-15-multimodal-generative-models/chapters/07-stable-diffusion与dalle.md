# 第 7 章：Stable Diffusion 与 DALL·E——把扩散公式组织成文生图系统

上一章讲了怎样给样本加噪、训练 denoiser 预测目标，以及 scheduler 怎样把状态逐步更新。本章沿用这些概念，追踪一张横向机器人海报怎样从 prompt 变成图像：文字先变成条件，denoiser 在 latent 中反复更新，VAE 最后解码，系统再检查标题和构图是否达标。

Stable Diffusion 和 DALL·E 经常被放在同一个句子里，但它们不是同一条工程路线：

- Stable Diffusion 代表一类在 VAE latent 空间进行扩散的系统；
- 早期 DALL·E 把图像离散化为 image tokens，再用自回归 Transformer 生成；
- DALL·E 2 使用文本到 CLIP image embedding 的 prior，再由扩散 decoder 生成图像；
- 后续文生图系统还可能使用 DiT、不同的文本编码器、flow-like 路径、蒸馏和多种控制模块。

本章不根据产品名称猜内部结构，而是把可公开核对的模块、公式和接口分开讲。读者会从完整的系统责任链理解：

1. VAE 为什么降低空间成本，却会带来重建边界；
2. text encoder 为什么不是“把 prompt 变成一个向量”这么简单；
3. denoiser、cross-attention、scheduler 和 CFG 如何共同决定一条采样轨迹；
4. negative prompt、seed、image-to-image、inpainting、outpainting 和 ControlNet 分别控制什么；
5. LoRA 个性化为什么既便宜又容易过拟合；
6. DALL·E 的离散 token、CLIP latent 和扩散 decoder 如何与 latent diffusion 比较；
7. 质量、文本遵循、组合关系、文字可读性、安全和成本应该怎样分别评估。

## 7.0 研究对象、资料与边界

### 7.0.1 本章研究的是系统契约

一个文生图系统不只是一个 denoiser。它至少包含：

~~~text
prompt
    -> tokenizer / text encoder
    -> positive and optional negative condition
    -> initial noise or encoded image latent
    -> denoiser + scheduler + optional guidance/control
    -> final latent
    -> VAE decoder
    -> image and system-level checks
~~~

每个箭头都是契约：

- tokenizer 决定文本如何切分和截断；
- text encoder 决定条件表示；
- denoiser 决定如何利用状态、时间和条件；
- scheduler 决定实际更新轨迹；
- VAE 决定像素和 latent 的转换；
- control 分支决定结构约束如何进入主干；
- 后处理和安全模块决定输出如何交付。

如果只更换其中一个模块，却没有同步检查 scaling、dtype、shape、时间网格和 prediction type，系统可能仍然运行，但生成质量已经不可比较。

### 7.0.2 资料层级

| 资料类型 | 能支持的内容 | 不能直接支持的内容 |
| --- | --- | --- |
| Latent Diffusion 原始论文 | latent diffusion、VAE、条件 cross-attention 的研究路线 | 任意 Stable Diffusion 版本的全部实现 |
| DALL·E、DALL·E 2 和 SDXL 论文 | 公开论文中的离散 token、CLIP latent prior/decoder 和 SDXL 设计 | 后续闭源产品的私有结构或所有 checkpoint 的组件 |
| ControlNet 原始论文 | 冻结主干、zero convolution 与结构条件分支的研究设计 | 任意控制模型的兼容性 |
| Diffusers v0.35.1 官方文档 | 指定版本的 pipeline、scheduler、img2img、inpainting、ControlNet 和 LoRA 接口 | API 默认值就是最佳质量，也不代表其他版本行为 |
| Diffusers v0.43.0 官方发布与当前接口文档 | 查询截至 2026-12-02 的公开组件和接口行为 | 所有模型家族都使用相同的组件组合或参数语义 |
| Stable Diffusion 3 论文 | 论文设置下的 rectified-flow 与 MM-DiT 设计 | Stable Diffusion 全系列或产品内部结构 |
| 开源 Stable Diffusion 仓库 | 特定 commit 的代码和配置 | 当前所有社区 checkpoint 的行为 |
| T2I-CompBench、GenEval、CLIPScore 等论文 | 公开评估任务和指标背景 | 一个指标等于人类整体偏好 |
| 本章 demo | shape、token、调用次数和预算算术 | 真实图像质量、版权安全和 prompt 理解 |

产品名称只能作为检索入口，不能作为架构证据。若一个系统没有公开其 text encoder、denoiser、VAE 或 scheduler，书稿只能说明公开可验证的部分，并把其余部分标成未知。

### 7.0.3 初学者和专家的两种地图

先看一条具体请求：“横向水彩海报，红色机器人在花园里读书，黄色小屋在右侧，标题写‘周末阅读’。”同一条请求经过四步：

1. tokenizer 把文字切成 token ID，text encoder 再把它们变成一串条件向量；这里要确认标题没有被截断。
2. 生成从随机 latent 开始。它是压缩空间里的多通道张量，不是已经画好的低清图片。
3. 每个采样步，denoiser 读取当前 latent、时间步和文字条件，输出模型训练时约定的预测；scheduler 按时间表把状态更新到下一步。CFG 可以加强文字条件，ControlNet 可以额外提供小屋位置或轮廓。
4. 最后 VAE 把 latent 解码成像素。系统还要检查中文标题是否可读、小屋是否在右侧，以及是否通过内容安全规则。

初学者先沿这四步说清“谁接收什么、做什么、交给谁”。做工程审查时，再把同一条路径补成可排查的契约：

| 检查位置 | 要记录的字段 | 出错时先问什么 |
| --- | --- | --- |
| 文本条件 | tokenizer、encoder、token 长度、截断位置 | “周末阅读”是否完整进入 encoder？正负条件如何组成 batch？ |
| latent | checkpoint、VAE、通道数、归一化与 scaling | denoiser 收到的状态分布是否与训练配置匹配？ |
| 采样循环 | prediction type、scheduler、时间网格、步数、seed、精度 | scheduler 是否按该 checkpoint 的输出解释预测？变更后比较是否公平？ |
| 控制与交付 | ControlNet 类型、预处理、mask 语义、后处理和安全版本 | 控制图是否与图像对齐？输出检查能否发现文字和结构错误？ |

这两层地图描述的是同一条执行路径：先理解端到端过程，再在每个接口上补足能复现和定位问题的字段。

### 7.0.4 本章不做的承诺

本章不会声称某个产品在所有 prompt、语言、分辨率和安全场景下都可靠，也不会把公开论文的实验分数写成当前服务的保证。文生图的质量、版权、身份模仿和高风险内容处理都需要目标系统的独立评估和治理。

这些限制也适用于架构比较和面试：公开论文/模型卡的分辨率、FID/CLIP/人工分、采样步数/guidance/训练数据与安全策略都绑定具体配置；生成质量高不等于条件遵循/文字/手部/时序/身份/安全/授权可靠。工程选择应记录模型/权重/版本/seed/scheduler/步数/分辨率/负提示/控制条件和内容安全，做目标任务/风险/成本/失败切片评估与回退；不能把“某产品效果很好”直接作为自部署方案的质量或合规保证。

## 7.1 文生图系统到底要完成什么

### 7.1.1 条件分布与系统输出

对“红色机器人读书”这条 prompt，系统可能生成不同的姿势、花园和光线；它不负责找回唯一一张原图，而是从符合条件的候选中生成一个样本。prompt 经过 tokenizer 和 text encoder 后才成为模型使用的条件表示。把最终图像记为 $x$、这个条件记为 $c$，系统的目标可以写成：

~~~math
x\sim p_\theta(x\mid c).
~~~

如果请求还带着位置草图 $C$、待编辑图片 $x_{\mathrm{in}}$ 或重绘区域 mask $m$，模型要处理的条件就更多：

~~~math
x\sim p_\theta(x\mid c,C,x_{\mathrm{in}},m).
~~~

不同任务只是条件集合不同：

- text-to-image：只有文本条件；
- image-to-image：文本加输入图像 latent；
- inpainting：文本加输入图像和 mask；
- ControlNet：文本加边缘、深度或姿态等结构条件；
- 个性化生成：文本加 checkpoint、LoRA 或 subject embedding。

### 7.1.2 生成成功不是“画面好看”一个事件

一个业务任务可能同时要求：

- prompt 中的对象出现；
- 对象属性正确；
- 对象数量正确；
- 空间关系正确；
- 文字可读；
- 风格符合要求；
- 多次采样有足够多样性；
- 不触发不允许的内容策略。

因此成功事件不应只写成“图片看起来不错”。例如商品海报要求文字正确时，审美高分不能抵消标题乱码；姿态控制要求骨架一致时，整体相似度不能替代关节关系。

### 7.1.3 Stable Diffusion 只是一个系统家族名称

“Stable Diffusion”在不同版本、社区 checkpoint 和 pipeline 中可能对应不同：

- VAE；
- text encoder；
- U-Net 或 Transformer denoiser；
- scheduler；
- control adapter；
- LoRA；
- tokenizer 和最大文本长度；
- 分辨率和 latent scaling。

因此本章使用“Stable Diffusion 类系统”描述公开的 latent diffusion pipeline，涉及具体参数时会说明那是示例配置，不把它当作所有版本的固定事实。

一个具体的后续路线是 Stable Diffusion 3 论文提出的 rectified-flow Transformer：MM-DiT 为文本和图像 token 使用分开的参数，并让两种 token 双向交换信息。论文将这些设计与其文本理解、文字生成和人类偏好实验联系起来；这是论文配置下的架构与实验结论，不是所有 Stable Diffusion pipeline 或同名产品的通用描述。[SD3 论文 v1](https://arxiv.org/abs/2403.03206v1)

## 7.2 Stable Diffusion 类系统的模块责任

### 7.2.1 总体数据流

训练时可以抽象为：

~~~text
image x0
    -> VAE encoder
    -> clean latent z0
    -> add noise at timestep t
    -> noisy latent zt
    -> denoiser(zt, t, text condition)
    -> epsilon / x0 / v target
    -> loss
~~~

推理时则是：

~~~text
prompt
    -> tokenizer
    -> text encoder
    -> condition embeddings
random latent zT
    -> denoiser + scheduler repeated K times
clean latent z0_hat
    -> VAE decoder
image
~~~

沿着机器人海报走一遍：prompt 变成条件表示，随机 latent 进入 denoiser；denoiser 的预测交给 scheduler 更新 latent，循环到设定的终点后，VAE 才把最终 latent 解码成图片。若最终标题不对，先判断文字是否被 tokenizer 截断或被 denoiser 忽略；若颜色和细节整体异常，再检查 VAE、latent scaling 和解码范围。VAE、text encoder、denoiser 和 scheduler 因此承担不同责任，替换其中一个时要复查它与前后模块的接口。

### 7.2.2 VAE encoder 和 decoder

先看一张 $512\times512$ RGB 输入。一个常见的 Stable Diffusion v1 配置会把它编码为 $4\times64\times64$ 的 latent：像素有 $512\times512\times3=786{,}432$ 个数，latent 有 $4\times64\times64=16{,}384$ 个数。去噪器在这个更小的状态上工作，最后再由 decoder 还原出近似图像。这个压缩减少状态规模，但不是无损压缩，小字、细线和纹理可能无法原样还原。

把编码器记为 $E_\phi$，解码器记为 $D_\psi$，输入图片为 $x$，得到的 latent 和重建图像可以写成：

~~~math
z=E_\phi(x),
\qquad
\hat{x}=D_\psi(z).
~~~

若 batch 大小为 $B$，空间压缩倍率为 $f$，latent 通道数为 $C_z$，输入尺寸为 $H\times W$，常见输出形状近似为：

~~~math
z\in
\mathbb{R}^{B\times C_z\times H/f\times W/f}.
~~~

$H$ 和 $W$ 如果不能整除 $f$，实际实现可能先 resize、pad 或使用卷积边界规则，不能只用整数除法猜最终 shape。

VAE 的责任是把像素表示转换成便于扩散的连续状态，并尽量保留生成任务需要的视觉信息。它不是无损压缩：

- 高频纹理可能被平滑；
- 小字和细线可能丢失；
- 颜色范围和归一化会影响 decoder；
- decoder 会引入重建误差；
- 换 VAE 可能改变 denoiser 看到的 latent 分布。

latent diffusion 的核心动机正是先通过感知压缩降低扩散状态的空间规模，再在该表示上做条件生成；压缩带来的细节损失也因此成为系统边界。[Latent Diffusion 论文 v2](https://arxiv.org/abs/2112.10752v2)

### 7.2.3 latent scaling 是接口的一部分

VAE 给出的 latent 还要按 checkpoint 约定缩放后才能送入 denoiser。以 CompVis 的 Stable Diffusion v1 推理配置为例，`scale_factor` 是 `0.18215`；若换 VAE、漏掉这个缩放或重复缩放，denoiser 接到的数值分布就会偏离训练时的输入。这个数值只属于该配置，不是 latent diffusion 的通用常数（[CompVis v1 inference config](https://github.com/CompVis/stable-diffusion/blob/main/configs/stable-diffusion/v1-inference.yaml)）。

一般地，把 VAE 编码结果记为 $z_{\mathrm{vae}}$，送入 denoiser 的模型 latent 记为 $z_{\mathrm{model}}$，缩放关系是：

~~~math
z_{\mathrm{model}}=s_z z_{\mathrm{vae}}.
~~~

解码前用同一缩放因子做逆变换：

~~~math
\hat{x}
=
D_\psi
\left(
\frac{z_{\mathrm{model}}}{s_z}
\right).
~~~

因此，$s_z$ 是组件接口的一部分，不是可以随意省略的装饰。如果训练时 denoiser 看到的 latent 方差与推理时不同，采样轨迹会偏离训练分布，可能表现为黑图、过曝、细节异常或 prompt 遵循下降。

检查 checkpoint 时要把 VAE、scaling factor、像素归一化范围、dtype 和 decoder 后处理一起记录。

### 7.2.4 Text encoder 的责任

prompt 先经过 tokenizer，再经过 text encoder：

~~~text
prompt
    -> tokenizer
    -> text token ids
    -> text encoder
    -> text hidden states
~~~

denoiser 可能接收整个 text hidden sequence，而不是一个简单的平均向量。text encoder 的版本会影响：

- 词语和短语的语义；
- 长 prompt 的截断；
- 多语言和特殊符号；
- 属性、关系和风格的表达；
- cross-attention 的 key/value 形状。

若 prompt 超过最大长度，后半部分可能被截断；如果 tokenizer 与 text encoder 不匹配，可能从 shape 上看不出错误，却导致语义变化。训练和推理必须固定 tokenizer、text encoder、模板和最大长度。

### 7.2.5 Denoiser 的责任

在海报采样的某一步，denoiser 输入当前 noisy latent、时间步和 text hidden states。它不会直接返回最终图像，而是返回训练时约定的去噪预测；scheduler 再把这份预测解释成一步状态更新。若 checkpoint 用 epsilon 训练，就按 epsilon 解读；若用 v prediction，就不能只因张量 shape 相同而把输出当成 epsilon。

例如输出可能是噪声预测：

~~~math
\hat{\epsilon}
=
\epsilon_\theta(z_t,t,E_c),
~~~

也可能是 velocity 预测：

~~~math
\hat{v}
=
v_\theta(z_t,t,E_c).
~~~

它负责估计当前噪声状态下的去噪方向，不负责决定 scheduler 的时间网格，也不负责把字符串直接变成像素。输出通道、归一化、时间 embedding 和条件路径必须与 scheduler 配套。

### 7.2.6 Scheduler 的责任

scheduler 接过 denoiser 的预测后，结合当前 latent 和时间步，算出下一状态。即使 denoiser 不变，换成另一种更新规则也可能改变海报的细节、构图和采样成本。它可能管理：

- alpha、sigma 和时间步；
- prediction type；
- 当前和下一时间步；
- 随机方差；
- solver 更新；
- clipping 和 scaling。

相同 denoiser 换 scheduler，可能得到不同结果；相同 scheduler 换 prediction type，也可能完全不兼容。实验记录必须把 scheduler 的配置保存下来，而不能只写“用了 Euler”。

## 7.3 Latent 空间的成本与形状

### 7.3.1 空间 cell 的压缩比

先用海报尺寸估一个比例：若输出为 $512\times512$，VAE 在高、宽方向各压缩 $8$ 倍，latent 网格就是 $64\times64=4{,}096$ 个位置，像素网格则有 $262{,}144$ 个位置，空间位置约为原来的 $1/64$。若 latent 有 $4$ 个通道、RGB 有 $3$ 个通道，元素数量约为原来的 $1/48$。这是状态元素数的比较，不表示端到端延迟也缩短 $48$ 倍。

一般地，图像宽高为 $H\times W$，VAE 在两个空间方向都压缩 $f$ 倍，latent 空间位置的比例为：

~~~math
R_{\mathrm{spatial}}
=
\frac{(H/f)(W/f)}{HW}
=
\frac{1}{f^2}.
~~~

若同时考虑 RGB 的 $3$ 个通道和 latent 的 $C_z$ 个通道，元素数量比例为：

~~~math
R_{\mathrm{element}}
=
\frac{C_z(H/f)(W/f)}
{3HW}
=
\frac{C_z}{3f^2}.
~~~

例如取 $f=8$、$C_z=4$，元素比例是：

~~~math
R_{\mathrm{element}}
=
\frac{4}{3\times64}
=
\frac{1}{48}
\approx0.0208.
~~~

这只是状态元素数量的粗略比例。实际成本还包括 VAE、denoiser 宽度、attention、activation、精度、CFG forward 次数和采样步数。

### 7.3.2 具体形状例子

以 $B=1$、$H=W=512$、$f=8$、$C_z=4$ 为例：

~~~math
z\in\mathbb{R}^{1\times4\times64\times64}.
~~~

latent 空间有 $4{,}096$ 个位置，RGB 图像有 $262{,}144$ 个像素位置。若把 latent 展平成 DiT patch token，patch size 取 $P=2$，则 token 数是：

~~~math
N_z
=
\frac{64}{2}\times\frac{64}{2}
=
1024.
~~~

如果 $P=1$，token 数为 $4{,}096$，attention 成本可能明显上升。latent 压缩和 patch 化是两个不同层次的降维，不能只记录其中一个。

### 7.3.3 分辨率不整除的处理

若 $H/f$ 或 $W/f$ 不是整数，系统可能：

- resize 到可整除尺寸；
- pad 后编码；
- crop 掉边界；
- 使用卷积输出的 floor/ceil 规则；
- 在 decoder 后再裁回目标尺寸。

输入 $513\times512$ 和 $512\times512$ 不一定只差一个像素的成本，它们可能进入不同的 latent shape。生产 pipeline 要把原始尺寸、预处理尺寸、latent 尺寸和最终裁剪记录在一起。

## 7.4 Text condition 与 cross-attention

### 7.4.1 文本 token 如何进入 denoiser

对“红色机器人在花园里读书”这条条件，每个去噪步里，latent 的图像特征会从文本特征中取用与当前状态有关的信息：latent 特征形成 query，文本 token 的特征形成 key 和 value；匹配分数决定哪些文本信息进入哪些 latent 位置。这是模型内部的加权信息混合，不表示 `robot` 这个词被硬绑定到某块最终像素区域。

把 latent hidden states 记为 $H_z$，文本 hidden states 记为 $E_c$，它们各自投影成 query、key 和 value：

~~~math
Q=H_z W_Q,
\qquad
K=E_c W_K,
\qquad
V=E_c W_V.
~~~

模型用 query-key 分数加权 value，得到 cross-attention 输出：

~~~math
\mathrm{Attn}(H_z,E_c)
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_h}}
\right)V.
~~~

沿用 $64\times64$ 的 latent 网格和 $77$ 个文本 token，一个 head、一个 layer、一个正向条件分支在一个采样步会形成 $4{,}096\times77=315{,}392$ 个逻辑 score 位置。若 CFG 同时算正向和负向条件，这类位置数要乘二；这只是逻辑配对数，融合 attention 可能不会把整张 score 矩阵存下来。

推广到批量、多个采样步和多层网络，设请求批量为 $B$、采样步数为 $K$、使用 cross-attention 的层数为 $L$；第 $\ell$ 层有 $H_{a,\ell}$ 个 head 和 $N_{z,\ell}$ 个 latent query，第 $j$ 个条件分支有 $N_{c,j}$ 个文本 token。每个分支、每层、每个 head 会形成 $N_{z,\ell}\times N_{c,j}$ 个逻辑 score 位置，因此累计计数可估为：

~~~math
C_{\mathrm{score}}
=
B K
\sum_{\ell=1}^{L}
H_{a,\ell}N_{z,\ell}
\sum_{j\in\mathcal{B}}N_{c,j}.
~~~

如果只想看一个 head、一个 layer 在完整 latent 网格上的累计数，则：

~~~math
C_{\mathrm{score},\ell}^{(1\ \mathrm{head})}
=
B K N_{z,\ell}
\sum_{j\in\mathcal{B}}N_{c,j}.
~~~

无 CFG 时，分支集合 \mathcal{B} 通常只含正向条件；经典 CFG 会同时计算正向和负向（或空）条件。把两路条件沿 batch 维拼在一次 U-Net 调用中可以减少函数调用次数，但不能省掉两路条件对应的计算。公式假设每步都执行所列条件分支；不同层 query 网格、head 数不同时按层求和。这个逻辑 cell 计数也不是峰值显存或 FLOPs：融合注意力可以不显式保存完整 score 矩阵，比较实现时应说明计数覆盖了哪些层和分支。

Latent Diffusion 论文把 cross-attention 作为接入文本等条件的通用机制之一；上式把这一关系展开为 score 张量的逻辑计数。[Latent Diffusion 论文 v2](https://arxiv.org/abs/2112.10752v2)

### 7.4.2 cross-attention 不是词到像素的硬对齐

“模型在生成汽车区域时 attend 到 car”是有用的直觉，但不是严格的可解释保证。attention 权重会随层、时间步、seed 和采样器变化；一个词可能参与多个区域，多个词也可能共同影响同一区域。

如果业务要求对象框、文字区域或结构约束，应使用显式 grounding、ControlNet、mask 或后验检测，而不能只把 attention heatmap 当作证据。

### 7.4.3 长 prompt、截断和权重

prompt 经过 tokenizer 后会有最大长度。超出部分可能被截断，也可能被分段编码，具体行为取决于实现。某些工具还提供 token weighting 或 prompt embedding 拼接，但这不是所有 checkpoint 的通用语义。

SDXL 是“文本条件不一定只有一路”的具体例子。Diffusers v0.35.1 的 SDXL pipeline 文档列出两个冻结文本编码器和两个 tokenizer：CLIP ViT-L/14 与 CLIP ViT-bigG/14；第二路还提供 pooled prompt embedding。该说明绑定 SDXL pipeline 的公开接口，不意味着一般 Stable Diffusion 都有双编码器。[SDXL 论文 v1](https://arxiv.org/abs/2307.01952v1)；[Diffusers v0.35.1 SDXL pipeline](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/stable_diffusion_xl)

工程上要记录：

- 原始 prompt；
- tokenized 长度；
- 截断位置；
- 分段或拼接方式；
- text encoder 版本；
- positive/negative 条件的实际长度。

如果 prompt 的关键约束在截断部分，生成失败不应首先归因于 denoiser。

## 7.5 Prompt、negative prompt 与 CFG

### 7.5.1 Prompt 是条件，不是程序

同一条海报请求可以把对象、属性、关系、风格和构图写清楚，例如：

~~~text
横向水彩海报：红色机器人在花园里读书，黄色小屋在右侧，
标题为“周末阅读”，光线柔和，顶部留出文字空间。
~~~

但 prompt 通常不是严格执行的程序。模型可能：

- 漏掉一个属性；
- 把两个对象关系画错；
- 把数量变成常见先验；
- 在长 prompt 中忽略后半段；
- 用训练分布中的常见构图替代罕见组合。

因此 prompt 遵循必须用组合关系、计数、空间和属性评估，而不能只看单张样例。

### 7.5.2 Negative prompt 的真实边界

negative prompt 常被作为负条件 $c_{\mathrm{neg}}$ 输入 CFG。它更接近“沿一个条件方向远离另一种条件”，不是逻辑上的禁止集合。它可能帮助降低模糊、低质量或某类常见伪影，但不保证：

- 目标对象永不出现；
- 结构错误一定消失；
- 版权或安全风险被识别；
- 所有 checkpoint 都有相同响应。

negative prompt 的效果受 text encoder、训练数据、CFG scale、scheduler 和 denoiser 共同影响。

### 7.5.3 CFG 的公式和成本

用一个标量看 CFG 怎样放大条件差异：假设负条件分支预测 $0.2$、正条件分支预测 $0.6$，guidance scale 为 $3$，合成结果是 $0.2+3(0.6-0.2)=1.4$。结果超过正条件的 $0.6$，因为 CFG 沿着“负到正”的方向继续外推；这些数只说明运算关系，不是图像质量或真实模型输出。

设 positive condition 为 $c_{\mathrm{pos}}$，negative 或空 condition 为 $c_{\mathrm{neg}}$。对应的预测记为 $\epsilon_{\mathrm{pos}}$ 和 $\epsilon_{\mathrm{neg}}$，常见组合式为：

~~~math
\hat{\epsilon}_{\mathrm{guided}}
=
\epsilon_{\mathrm{neg}}
+
s
\left(
\epsilon_{\mathrm{pos}}
-
\epsilon_{\mathrm{neg}}
\right).
~~~

这里 $s$ 是 guidance scale。按这一公式的约定：

- $s=0$ 是负条件预测；
- $s=1$ 等于正条件预测；
- $s>1$ 放大从负条件到正条件的方向。

某些库的参数名和内部约定不同，不能只看变量名。CFG 通常使每个采样步至少需要正负两次 denoiser 计算；实现也可以把两种条件拼成一个 batch 来提高硬件利用率，但数学上的 forward 数仍应如实记录。[Classifier-Free Guidance 论文 v1](https://arxiv.org/abs/2207.12598v1)；[Diffusers v0.35.1 Stable Diffusion 固定源码](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py)

### 7.5.4 guidance scale 的折中

s 较低时，样本可能更有多样性，但 prompt 遵循较弱；s 较高时，条件方向更强，但可能出现：

- 过饱和；
- 局部结构被拉坏；
- 多个对象粘连；
- 纹理不自然；
- seed 间多样性下降。

比较 guidance 时应固定 prompt、seed、scheduler、步数、分辨率和 VAE，并同时报告条件遵循、图像质量、多样性和失败率。

## 7.6 Seed、scheduler 与实验可复现

### 7.6.1 seed 控制的是什么

可以把同一条海报请求用固定 seed 跑两次；若模型、scheduler 和硬件等条件也相同，初始噪声通常相同，结果才有机会复现。seed 通常影响初始噪声和采样过程中的随机项：

~~~text
seed
    -> initial noise
    -> denoising trajectory
    -> generated image
~~~

在相同 checkpoint、VAE、text encoder、scheduler、精度、硬件和后处理下，相同 seed 往往能得到相同或接近的结果。只要换了 scheduler 或精度，即使 seed 不变，latent 的后续轨迹也可能改变。它不是跨框架、跨版本的全局内容 id。

### 7.6.2 为什么相同 seed 仍可能改变

结果可能因为以下变化而不同：

- text encoder 或 tokenizer 版本；
- scheduler 时间网格；
- VAE scaling；
- GPU kernel 和精度；
- batch 中的并行顺序；
- CFG 拼 batch 的实现；
- 采样器随机项；
- image resize 和 crop；
- checkpoint 或 LoRA 权重。

因此复现实验要保存完整配置，而不是只保存 seed。

### 7.6.3 scheduler 比较的实验矩阵

至少固定：

- checkpoint；
- VAE；
- prompt 和 negative prompt；
- seed 集合；
- 分辨率；
- batch；
- precision；
- guidance scale；
- 输出后处理。

再改变 scheduler、步数或 solver。否则一个所谓的 scheduler 提升，可能其实来自不同的初始噪声或不同的 latent scaling。

## 7.7 Image-to-Image、Inpainting 与 Outpainting

### 7.7.1 Image-to-Image

假设海报已经有了一张粗略草图：机器人和小屋位置基本正确，但颜色和背景还要重画。Image-to-image 会先把草图编码成 latent，再按设定强度加噪；强度越大，原来的构图越容易被改写。对同一 latent $z_0$，在时间步 $t$ 得到带噪状态的关系是：

~~~math
z_t
=
\sqrt{\bar{\alpha}_t}z_0
+
\sqrt{1-\bar{\alpha}_t}\epsilon.
~~~

然后从这个中间状态开始反向采样。denoising strength 通常决定 t 或时间步起点，但不同 pipeline 的参数映射可能不同。

做一个可复算的离散索引例子：假设总步数为 $30$、strength 为 $0.55$，本文的教学映射先算活动步数 $\min(\lfloor30\times0.55\rfloor,30)=16$，再算起始索引 $\max(30-16,0)=14$。这里的 $14$ 是教学用列表索引，不是 scheduler 的真实 timestep。Diffusers v0.43.0 文档说明 strength 越高，加入的噪声步数越多；具体 timestep 列表仍由 pipeline 和 scheduler 决定（[Diffusers v0.43.0 img2img 文档](https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/img2img)）。旧版固定接口也可用于比较版本行为（[Diffusers v0.35.1 img2img API](https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/stable_diffusion/img2img)）。

强度低：

- 原图结构和颜色保留较多；
- prompt 主要做局部调整；
- 输入噪声较少。

强度高：

- 模型有更大自由度；
- 原图身份和布局更容易改变；
- 输出更接近从噪声重新生成。

不要把 strength 当成一个跨实现统一的物理量。应在目标 pipeline 中核对它如何转换为 scheduler timesteps。

### 7.7.2 Inpainting 的 mask 语义

继续编辑这张海报：设两个 latent 位置分别代表标题区和机器人区，$m=[1,0]$ 表示重绘标题位置、保留机器人位置。新生成状态是 $z_t^{\mathrm{new}}=[0.9,0.3]$，原海报在同一噪声时间步的状态是 $z_t^{\mathrm{orig}}=[0.4,0.8]$；逐位置混合后得到 $[0.9,0.8]$。这里 $z_t^{\mathrm{orig}}$ 是已按同一 $t$ 加噪的原图 latent，不是干净的 $z_0$。

使用 $m=1$ 表示重绘、$m=0$ 表示保留时，简化的混合关系为：

~~~math
z_t^{\mathrm{mix}}
=
m\odot z_t^{\mathrm{new}}
+
(1-m)\odot z_t^{\mathrm{orig}}.
~~~

真实实现可能在像素空间、latent 空间或不同时间步混合，也可能对边界做额外处理。Diffusers 文档中白色表示重绘、黑色表示保留；进入本文公式前需先把图像 mask 转换成一致的 $0/1$ 语义。其他工具也可能采用相反约定，不能凭颜色猜测（[Diffusers inpainting 文档](https://huggingface.co/docs/diffusers/using-diffusers/inpaint)）。

Inpainting 的难点包括：

- mask 边缘接缝；
- 光照和透视一致；
- 新旧对象的语义冲突；
- 原图上下文是否被过度改动；
- mask 外区域是否发生漂移。

### 7.7.3 Outpainting

Outpainting 把画布扩大，在新增区域生成内容，同时保持原区域的结构和风格。它比普通 text-to-image 多一个边界一致性问题：

- 新旧区域的光照要衔接；
- 透视和地平线要连续；
- 原区域不能被无意重绘；
- prompt 的新内容不能破坏原主题。

评估 outpainting 时要分别看新增区域质量、边界连续性和原区域保持率。

## 7.8 ControlNet 与结构控制

### 7.8.1 ControlNet 解决什么问题

prompt 适合表达“画什么”，但很难精确表达一个姿态骨架、边缘轮廓或深度布局。ControlNet 类方法引入额外结构条件 $C$，例如：

- canny edge；
- depth；
- pose；
- segmentation；
- sketch；
- line art。

它的目标不是让文本条件消失，而是让主干同时接收语义和结构。

### 7.8.2 残差注入的抽象

假设基础 denoiser 某一层的特征是 $[0.2,0.8]$，结构控制分支根据草图给出残差 $[-0.2,0.4]$，控制强度取 $0.5$，加权后这一层得到 $[0.1,1.0]$。这个玩具计算只说明“控制分支产生的改变量会加回主干特征”；原始 ControlNet 还包含多层复制网络和零初始化卷积，不能缩成一个加法式子。

把基础网络第 $l$ 层的 hidden state 记为 $h_l^{\mathrm{base}}$，控制分支输出记为 $r_l(C)$，抽象的残差注入关系是：

~~~math
h_l^{\mathrm{out}}
=
h_l^{\mathrm{base}}
+
\lambda_l r_l(C).
~~~

这里 $\lambda_l$ 控制某层注入多少残差。原始 ControlNet 将预训练主干冻结，并在可训练分支与主干间使用零初始化卷积；训练开始时零卷积输出为零，因此控制支路起步时不改变原有主干输出，之后再学习注入控制特征。上面的算例不是论文或模型的实测输出（[ControlNet 论文 v1](https://arxiv.org/abs/2302.05543v1)）。

### 7.8.3 结构条件的预处理契约

ControlNet 的条件图不是任意图片。要记录：

- 条件生成器版本；
- 颜色和通道；
- 空间尺寸；
- 是否归一化；
- 边缘阈值、深度模型或姿态模型；
- 条件与原图是否对齐；
- control scale 和注入层。

边缘图错位一个 crop，模型可能仍然生成一张“合理图片”，但姿态和结构已经不再对应输入。当前 Diffusers 控制指南要求把条件图 resize 到 pipeline 的图像尺寸；实际任务还要固定预处理器和裁剪方式（[Diffusers v0.43.0 ControlNet 文档](https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/controlnet)）。

### 7.8.4 prompt 与 ControlNet 的责任分工

常见理解是：

- prompt 提供对象、属性和风格；
- ControlNet 提供位置、轮廓、深度或姿态；
- scheduler 和 guidance 决定采样路径；
- VAE 决定最终像素还原。

这是责任分工，不是严格隔离。prompt 仍会改变结构解释，control scale 也会影响语义表现。评估应分别做只改 prompt、只改控制图和同时改变两者的配对实验。

## 7.9 LoRA 与个性化生成

### 7.9.1 LoRA 的参数化

看一个投影矩阵的参数量：若基础权重是 $4096\times4096$，完整矩阵有 $16{,}777{,}216$ 个参数。rank 为 $8$ 时，LoRA 只需两个小矩阵，形状分别为 $8\times4096$ 和 $4096\times8$，合计 $65{,}536$ 个可训练参数，约占这个矩阵的 $0.39\%$。这比较的是单个矩阵的可训练参数，不是整次训练的显存或算力比例。

LoRA 冻结原权重 $W$，训练一个低秩增量并加回原权重：

~~~math
W'
=
W+\frac{\alpha}{r}BA,
~~~

其中 A、B 是低秩矩阵，r 是 rank，alpha 是缩放系数。训练时只更新 A、B 或少量相关参数。

若原矩阵 $W\in\mathbb{R}^{d_{out}\times d_{in}}$，一个常见约定是 $A\in\mathbb{R}^{r\times d_{in}}$、$B\in\mathbb{R}^{d_{out}\times r}$，并要求 $1\leq r\leq\min(d_{in},d_{out})$。在这个约定下，LoRA 新增的可训练参数量为 $r(d_{in}+d_{out})$；alpha 只改变更新的缩放，不改变参数量。不同库可能交换 A/B 的命名，因此计算参数量时要以实际矩阵 shape 为准。低秩更新的核心形式是冻结 $W$ 并训练分解矩阵 $A,B$；矩阵方向和缩放需按具体实现定义。[LoRA 原论文 v2](https://arxiv.org/abs/2106.09685v2)

在 Stable Diffusion/SDXL 中，LoRA 可以加载到 U-Net，也可以加载到 text encoder；DiT 类模型的去噪主干通常是 Transformer，LoRA 的目标模块随架构改变。选择哪个模块，会影响它更可能改变语言条件、风格、角色特征还是局部结构（[Diffusers v0.43.0 LoRA 文档](https://huggingface.co/docs/diffusers/v0.43.0/en/tutorials/using_peft_for_inference)）。

### 7.9.2 为什么个性化便宜

LoRA 不需要复制和更新全部 base model 参数，通常降低：

- 可训练参数量；
- 优化器状态；
- checkpoint 体积；
- 多风格部署成本。

但计算不一定按参数比例下降。训练仍要执行完整或大部分 denoiser forward，激活和 VAE 成本仍然存在。

DreamBooth 与 LoRA 处在不同概念层次。DreamBooth 是用少量主体图像、唯一标识词和 prior-preservation 等设计做 subject-driven 个性化微调的方法；LoRA 是表示权重更新的一种低秩参数化，可以作为 DreamBooth 微调时的更新路径。Diffusers v0.35.1 将 DreamBooth 与 DreamBooth-LoRA 分列为训练脚本，说明二者可以组合，而不是同一层面的互斥算法。[DreamBooth 论文 v1](https://arxiv.org/abs/2208.12242v1)；[Diffusers v0.35.1 training overview](https://huggingface.co/docs/diffusers/v0.35.1/en/training/overview)

### 7.9.3 过拟合和身份风险

个性化数据过少或重复过高时，LoRA 可能：

- 只记住训练构图；
- 把人物身份绑定到无关背景；
- 污染 base model 的通用风格；
- 对不同 prompt 泛化差；
- 放大隐私、肖像和版权风险。

评估至少要包含训练主体的不同角度、不同背景、不同构图、负面 prompt、未见 prompt 和不应出现的属性。能复现训练图不等于个性化成功。

## 7.10 DALL·E 路线与 Stable Diffusion 的比较

### 7.10.1 早期 DALL·E：离散 image token 自回归

先看一个只有三个图像 token 的教学序列：模型根据文字先生成 $y_1$，再看文字和 $y_1$ 生成 $y_2$，最后看文字及前两个 token 生成 $y_3$。早期 DALL·E 把这条自回归路径扩展到更长的离散 image token 序列：

~~~text
image
    -> discrete image tokenizer
    -> image token sequence
text + previous image tokens
    -> autoregressive Transformer
    -> next image token
~~~

若文本 token 序列为 $u$，图像 token 序列为 $y_1,\ldots,y_M$，整张图像的条件概率按每一步的 next-token 概率相乘：

~~~math
p(y_{1:M}\mid u)
=
\prod_{m=1}^{M}
p_\theta(y_m\mid u,y_{1:m-1}).
~~~

训练时最大化这些 next-token 概率，等价于最小化负对数似然：

~~~math
\mathcal{L}_{\mathrm{AR}}
=
-\sum_{m=1}^{M}
\log p_\theta(y_m\mid u,y_{1:m-1}).
~~~

优点是与语言模型训练形式统一，文本和图像 token 可以放进同一自回归框架；代价是高分辨率会带来很长的图像 token 序列，生成延迟和 tokenizer 质量都很关键。
[早期 DALL·E 论文 v2](https://arxiv.org/abs/2102.12092v2)

### 7.10.2 token 成本的手算

一个 $32\times32$ 的离散图像 token 网格已经有 $1{,}024$ 个图像 token；如果再加 $16$ 个文本 token 和少量特殊 token，Transformer 需要处理的序列会超过 $1{,}040$ 个位置。一般地，若网格宽高均为 $G$，图像 token 数量为：

~~~math
M=G^2.
~~~

文本序列长度为 $T_{\mathrm{text}}$、特殊 token 数为 $T_{\mathrm{special}}$ 时，总长度近似为：

~~~math
T_{\mathrm{AR}}
=
T_{\mathrm{text}}+G^2+T_{\mathrm{special}}.
~~~

自回归生成还要逐 token 产生 M 次输出。KV cache 可以降低部分重复计算，但不能消除长序列的总生成步数。

### 7.10.3 DALL·E 2：CLIP image latent prior 与 decoder

DALL·E 2 把“理解文字应该对应什么图像表示”和“根据该表示画出像素”分成两段。第一段 prior 根据 caption 预测 CLIP image embedding；第二段 diffusion decoder 再根据这个图像表示（可选结合文字）生成图片：

~~~text
text
    -> text embedding
    -> prior
    -> CLIP image embedding
    -> diffusion decoder
    -> image
~~~

若把 caption 记为 $y$、中间的图像表示记为 $z_{\mathrm{img}}$，两段条件关系可写成：

~~~math
z_{\mathrm{img}}
\sim
P_\theta(z_{\mathrm{img}}\mid y),
~~~

~~~math
x
\sim
P_\psi(x\mid z_{\mathrm{img}},y).
~~~

这里 $y$ 是 caption；论文还允许 prior 使用由 $y$ 确定的 CLIP text embedding，decoder 也可选用 caption 条件。第一阶段 prior 预测 CLIP image embedding，第二阶段 decoder 根据该 image embedding（以及可选的 caption 条件）生成图片。论文报告保留 decoder 的文本条件路径，但发现它对其研究的某些能力帮助有限。它和 Stable Diffusion 的主要区别不只是“一个用了 CLIP、一个用了 VAE”，而是条件在系统中的位置不同：[DALL·E 2 论文 v1](https://arxiv.org/abs/2204.06125v1)

- Stable Diffusion 类系统通常直接用 text encoder hidden states 条件化 latent denoiser；
- DALL·E 2 的公开论文路线先预测 CLIP image representation，再由 decoder 生成图片。

这两种路线都可能使用 diffusion，但 diffusion 所处的阶段和条件接口不同。

### 7.10.4 产品名称不能替代公开结构

对于后续 DALL·E 产品或闭源文生图服务，公开名称不能自动证明其内部是早期自回归路线、DALL·E 2 的 prior-decoder 路线、latent diffusion、DiT、flow matching，还是混合架构。书稿只能引用公开论文、官方说明或可复现实现，不能从产品输出反推全部内部组件。

OpenAI 的 DALL·E 3 System Card（2023-10-03）提供了一个产品编排层的例子：它描述 ChatGPT/GPT-4 会把用户较模糊的图像请求扩写成发送给 DALL·E 3 的详细 prompt，并记录风险评估与缓解工作。该系统卡支持关于公开产品集成和安全流程的说明；不应把它当作 text encoder、denoiser 或 latent 表示的完整架构披露。[OpenAI DALL·E 3 System Card](https://openai.com/index/dall-e-3-system-card/)

### 7.10.5 两类路线的工程比较

| 维度 | 离散 token 自回归 | latent diffusion |
| --- | --- | --- |
| 状态 | 离散 image tokens | 连续像素或 latent |
| 训练目标 | next-token likelihood | epsilon、x0、v 或其他去噪目标 |
| 生成方式 | 按 token 顺序生成 | 迭代更新整个状态 |
| 主要成本 | token 序列长度和生成步数 | denoiser forward 次数和每步计算 |
| 条件方式 | prefix、cross-attention 或统一 token | text conditioning、CFG、control |
| 主要瓶颈 | tokenizer 和长序列 | sampler、VAE、latent 细节和多步延迟 |
| 优势 | 与语言模型统一 | 连续图像、编辑和控制生态成熟 |
| 边界 | 高分辨率序列长 | 少步采样和细节保真需要专门优化 |

不存在不带任务条件的绝对优劣。若目标是统一多模态 token 建模，自回归路线有吸引力；若目标是高质量图像生成和丰富的连续控制，latent diffusion 的工程生态更直接。

## 7.11 文生图评估：不要用一个分数代表一切

### 7.11.1 评估维度

一套可用的评估至少分为：

1. 视觉质量；
2. prompt 遵循；
3. 属性和组合关系；
4. 空间布局；
5. 数量和文字；
6. 多样性；
7. 编辑保持率；
8. 安全与隐私；
9. 延迟、显存和成本。

不同维度可能互相冲突。提高 guidance 可能改善 prompt 遵循，却降低多样性；提高分辨率可能改善文字，却增加延迟；LoRA 可能提升角色相似度，却损害背景泛化。

### 7.11.2 FID 的适用边界

先看一维特征的玩具比较：真实集合的均值为 $\mu_r=1$、生成集合的均值为 $\mu_g=2$，方差分别为 $\Sigma_r=4$、$\Sigma_g=1$。均值项是 $(1-2)^2=1$，协方差项是 $4+1-2\sqrt{4\times1}=1$，总距离为 $2$。FID 把这个计算推广到所选图像特征空间里的高维均值和协方差：

~~~math
\mathrm{FID}
=
\|\mu_r-\mu_g\|_2^2
+
\mathrm{Tr}
\left(
\Sigma_r+\Sigma_g
-2\left(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2}\right)^{1/2}
\right).
~~~

这个数只演示公式代入，不是图像集评测分数。真实计算中的均值和协方差来自指定特征提取器、图像预处理和样本集合；迹 $\mathrm{Tr}$ 把矩阵对角线元素相加。FID 衡量的是这些特征上的总体分布距离，不直接回答图片是否遵循 prompt；样本量与实现口径也要固定。一个模型可能有不错的 FID，却漏掉 prompt 中的第二个对象。[Heusel et al., FID 原论文 v6](https://arxiv.org/abs/1706.08500v6)

### 7.11.3 CLIPScore 与语义对齐

CLIPScore 原论文研究的是图像描述评估；在文生图中把图像和 prompt embedding 的相似度用作参考无关的语义对齐代理时，应把它看成迁移来的切片信号，而非已经覆盖整体文生图质量的指标。它有这些局限：

- 对数量和空间关系不敏感；
- 可能偏好常见语义；
- 不能保证文字正确；
- 不等于人类整体审美；
- 会受到 CLIP 模型和 prompt 表达影响。

因此 CLIPScore 适合和组合关系、人工偏好、文字识别及安全评估并列使用。[CLIPScore 原论文 v3](https://arxiv.org/abs/2104.08718v3)

### 7.11.4 组合关系与 prompt benchmark

复杂 prompt 应拆成可核验的 claims，例如检查机器人颜色、手里是否有书、小屋是否在右侧，以及标题是否出现在顶部：

- 机器人是红色；
- 机器人正在读书；
- 黄色小屋位于画面右侧；
- “周末阅读”出现在顶部且可读。

GenEval、T2I-CompBench 等公开研究可以作为组合、属性和关系评估的入口，但具体 benchmark 的覆盖、图像分布和判定器有边界。GenEval 以对象为中心检查数量、颜色、位置和属性绑定；T2I-CompBench 分析属性绑定、对象关系和复杂组合。它们应作为覆盖不同问题的评测入口，而非单一总分的通用能力证明。目标业务应建立自己的 prompt suite，并记录每个 claim 的成功事件。[GenEval v1](https://arxiv.org/abs/2310.11513v1)；[T2I-CompBench 会议版 v2](https://arxiv.org/abs/2307.06350v2)

### 7.11.5 文字专项评估

文生图中的文字需要独立测量：

- 字符可读率；
- OCR exact match；
- 字符编辑距离；
- 字号和字体切片；
- 文字位置；
- 多语言切片；
- 文字与背景对比度。

“海报整体好看”不能证明标题正确。对商品、票据和 UI 生成，文字错误可能比风格错误更严重。

### 7.11.6 编辑任务的保持率

image-to-image、inpainting 和 outpainting 要同时看：

- 新目标是否生成；
- 不应改变的区域保持率；
- 边界是否连续；
- 颜色、光照、透视是否一致；
- mask 外区域是否漂移。

可以用像素或特征差异做辅助，但编辑成功通常需要任务专门的结构和人工评估。

### 7.11.7 人工评估与单位成本

人工评估要固定 rubric、样本、随机化和盲测条件，至少区分质量、遵循、关系、文字、安全和偏好。不要让评审者只看一张图就给整体分。

假设三次合成请求分别花费 $0.02$、$0.03$、$0.05$ 美元；两张通过了预先定义的标题和版式检查，总成本是 $0.10$ 美元，单位成功任务成本就是 $0.05$ 美元。失败请求仍计入成本，只是不进入成功数分母。这些金额只是教学输入，不是服务报价。

推广到一批请求：令第 $i$ 个请求成本为 $C_i$，$S_i=1$ 表示该结果通过支持业务目标的验收，否则为 $0$。单位成功任务成本为：

~~~math
C_{\mathrm{per\ success}}
=
\frac{\sum_i C_i}
{\sum_i\mathbf{1}[S_i=1]}.
~~~

要求成功事件分母大于零；评估窗口内没有一个满足业务目标的结果时，单位成功任务成本未定义，不能用零或无穷大掩盖“尚无成功证据”。如果任务要求“生成含正确文字的海报”，只有通过文字和版式检查的样本才能进入成功分母。只以“返回一张图片”计成功，会使成本数字失真。

## 7.12 安全、版权与 provenance

### 7.12.1 内容安全是独立系统层

diffusion 数学只描述如何采样，不自动解决：

- 色情、暴力和违法内容；
- 名人肖像和 deepfake；
- 商标、品牌和身份冒用；
- 医疗、政治等高风险误导；
- 训练数据许可；
- 用户图片隐私；
- 生成内容的 provenance。

安全控制可能包含输入分类、输出分类、拒绝策略、人工复核、审计日志和水印，但每一层都应独立测量误报、漏报和绕过方式。

### 7.12.2 风格模仿与身份问题

“某艺术家风格”既涉及模型能力，也涉及数据、许可和产品政策。技术上可以把它当成条件或个性化任务，治理上还要判断是否涉及活跃艺术家、商业品牌、个人身份或误导性仿冒。

LoRA、文本 embedding 和 prompt 组合可以放大这种风险。训练和部署记录应包含数据来源、主体同意、删除路径和输出标记，而不是只记录权重文件名。

### 7.12.3 Provenance 不等于质量证明

水印、metadata 或生成标记可以帮助追踪来源，但它们不能证明图片内容真实，也不能证明没有被后处理。以 C2PA 2.5 为例，manifest 将签名 claim、provenance assertions 和内容绑定在可验证单元中；验证可检查 claim 与资产的关联、格式和篡改状态，但规范不判断 assertions 所述内容本身是否真实。由于 C2PA 是 opt-in 机制，缺少凭证也不能单独证明图片不是生成的。provenance、内容质量和安全判断是三个不同问题。[C2PA 技术规范 2.5 §§1.1–1.3](https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html)

## 7.13 贯穿案例：一张可控的机器人海报

### 7.13.1 业务请求

用户希望生成：

~~~text
一张横向水彩海报：红色机器人在花园里读书，黄色小屋在右侧，
标题写“周末阅读”，画面柔和、留出顶部文字空间。
~~~

这个请求同时包含：

- 对象：机器人、书、花园、小屋；
- 属性：红色、黄色、水彩；
- 空间关系：小屋在右侧；
- 文字：固定标题；
- 构图：顶部留白；
- 质量：柔和；
- 可能的安全和版权策略。

### 7.13.2 选择 pipeline

一种合理的系统设计是：

1. text encoder 读取语义和风格；
2. latent denoiser 生成整体构图；
3. ControlNet 或 layout condition 约束小屋和顶部区域；
4. inpainting 专门修复标题；
5. OCR 和版式检测验证“周末阅读”；
6. 失败时重新生成文字区域，而不是只提高 guidance。

如果模型对中文文字不稳定，直接要求 denoiser 一次性生成标题看起来步骤更少，却可能频繁失败。分层 pipeline 会增加编辑和 OCR 开销；只有在固定标题验收条件下测得成功率提升足以抵消这笔开销，单位成功任务成本才会下降。

### 7.13.3 形状和成本

把这张海报输出设为 $768\times512$，VAE 每个空间方向压缩 $8$ 倍、latent 有 $4$ 个通道，batch 为 $1$。所以 latent 的高宽是 $96\times64$，张量形状为：

~~~math
z\in
\mathbb{R}^{1\times4\times96\times64}.
~~~

latent 空间有 $96\times64=6{,}144$ 个位置。若每步 CFG 分别计算正负两条条件分支，$30$ 步就要计算 $30\times2=60$ 个逐分支 denoiser forward-equivalents：

~~~math
N_{\mathrm{denoiser\_forward\_equiv}}
=
30\times2=60.
~~~

这 60 计的是每个采样步的正向、负向分支各一次；实现可以把两路拼入一个 batch 后只调用 U-Net 30 次，也可以分别调用 60 次，所以它不等于函数调用数。

若某一层、某一个 head 的 cross-attention query 网格有 6144 个位置，文本条件长度为 77，则这一分支在单层单步的逻辑 score-cell 数为：

~~~math
C_{\mathrm{step}}
=
6144\times77
=
473088.
~~~

若正、负条件各有 77 个 token，则同一 head、layer、step 两分支共 946,176 个逻辑 score cells，30 步累计为 28,385,280。它只计这一个 query 网格下的一个 head 和一个 layer；完整逻辑计数还要乘实际 head/layer 并累加各层 query 网格。逻辑 cell 数不等于 FLOPs 或峰值显存，融合注意力实现可能不会显式存下整张 score 矩阵。

### 7.13.4 失败诊断

如果机器人和小屋都出现，但标题乱码，优先检查文字专项生成和 inpainting；如果标题正确但小屋不在右侧，检查 ControlNet 或 layout 条件；如果每个 seed 都有相同构图，检查初始噪声和 guidance；如果图像颜色整体异常，检查 VAE scaling 和 decoder 范围；如果输出违反策略，检查输入/输出安全层，而不是继续调 scheduler。

### 7.13.5 评估记录

每次实验至少保存：

- prompt、negative prompt；
- seed；
- checkpoint、VAE、text encoder；
- scheduler、步数、guidance；
- 分辨率和 crop；
- ControlNet 类型、条件图和 scale；
- OCR 结果；
- 结构关系结果；
- 生成耗时和显存；
- 是否进入成功分母。

这样才能比较“更好的图片”究竟来自模型、采样器、seed 还是后处理。

## 7.14 最小可运行 pipeline 审计

下面的程序只使用 Python 标准库，不生成图片。它把一个简化文生图请求转换成可手算的报告，检查：

- latent shape；
- latent 空间与像素空间比例；
- positive/negative text condition shape；
- CFG 造成的逐分支 denoiser forward-equivalents；
- 一个 full-resolution latent query 网格、单个 head/layer 的 cross-attention 逻辑 score-cell 数；
- image-to-image 的教学活动步数和列表起始索引；
- ControlNet 条件 shape；
- 离散 image token 路线的序列成本。

其中 tokenizer 只是按空格和逗号切分的教学替代，不代表真实 tokenizer。latent shape 使用整数 ceiling 计算 ceil(H/scale)，作为便于预算估算的教学约定，不是任意 VAE 的输出契约。尺寸、shape 元素要求正整数；denoising strength 和 guidance scale 要求有限实数，避免 Python 把 bool 静默当作数值。CFG 开关采用经典 Stable Diffusion pipeline 的 guidance_scale>1 约定；分支合 batch 时一次函数调用仍会处理两路条件。cross-attention 数只覆盖每个样本的 full-resolution latent 网格，不乘 head/layer 数，因而报告字段明确按 per-full-resolution-head-layer 命名；逻辑 score cells 不能当作峰值显存或 FLOPs。img2img 起始索引也是教学列表映射，真实 scheduler timesteps 由版本与 pipeline 决定。[Diffusers v0.35.1 text-to-image pipeline](https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/stable_diffusion/text2img)；[img2img API](https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/stable_diffusion/img2img)

状态：已验证（2026-11-12；Python 3.12.9；仅 Python 标准库；CPU）。

~~~python
import math


def simple_tokenize(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return [tok for tok in text.replace(",", " ").split() if tok]


def require_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def require_nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def is_finite_real(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def latent_shape(batch, height, width, vae_scale, latent_channels):
    for value, name in (
        (batch, "batch"),
        (height, "height"),
        (width, "width"),
        (vae_scale, "vae_scale"),
        (latent_channels, "latent_channels"),
    ):
        require_positive_int(value, name)
    # Teaching convention only; this is not a generic VAE shape guarantee.
    return (
        batch,
        latent_channels,
        (height + vae_scale - 1) // vae_scale,
        (width + vae_scale - 1) // vae_scale,
    )


def elem_count(shape):
    if not isinstance(shape, (list, tuple)) or not shape:
        raise ValueError("shape must be a non-empty list or tuple")
    for dim in shape:
        require_positive_int(dim, "shape dimension")
    total = 1
    for dim in shape:
        total *= dim
    return total


def audit_text_to_image_pipeline(config):
    for field in (
        "batch",
        "height",
        "width",
        "vae_scale",
        "latent_channels",
        "steps",
        "control_channels",
        "max_text_tokens",
        "text_hidden",
        "dalle_grid",
        "dalle_text_tokens",
    ):
        require_positive_int(config[field], field)
    require_nonnegative_int(config["special_tokens"], "special_tokens")
    if config["max_text_tokens"] < config["special_tokens"]:
        raise ValueError("max_text_tokens must include special tokens")
    if not is_finite_real(config["denoising_strength"]):
        raise ValueError("denoising_strength must be a finite real number")
    if not 0.0 <= config["denoising_strength"] <= 1.0:
        raise ValueError("denoising_strength must be in [0, 1]")
    if not is_finite_real(config["guidance_scale"]):
        raise ValueError("guidance_scale must be a finite real number")
    if config["guidance_scale"] < 0.0:
        raise ValueError("guidance_scale must be non-negative")
    prompt_tokens = simple_tokenize(config["prompt"])
    negative_tokens = simple_tokenize(config["negative_prompt"])

    text_tokens = min(
        config["max_text_tokens"],
        len(prompt_tokens) + config["special_tokens"],
    )
    negative_text_tokens = min(
        config["max_text_tokens"],
        len(negative_tokens) + config["special_tokens"],
    )
    if text_tokens <= 0 or negative_text_tokens <= 0:
        raise ValueError("text conditions must contain at least one token")

    z_shape = latent_shape(
        config["batch"],
        config["height"],
        config["width"],
        config["vae_scale"],
        config["latent_channels"],
    )
    latent_spatial_cells = z_shape[2] * z_shape[3]
    pixel_elements = (
        config["batch"] * config["height"] * config["width"] * 3
    )
    latent_elements = elem_count(z_shape)

    cfg_enabled = config["guidance_scale"] > 1.0
    denoiser_forward_equivalents = (
        config["steps"] * (2 if cfg_enabled else 1)
    )
    condition_tokens_per_step = (
        text_tokens + negative_text_tokens
        if cfg_enabled
        else text_tokens
    )
    cross_attention_score_cells_per_fullres_head_layer = (
        config["batch"]
        * config["steps"]
        * latent_spatial_cells
        * condition_tokens_per_step
    )

    img2img_active_steps = min(
        int(config["steps"] * config["denoising_strength"]),
        config["steps"],
    )
    img2img_start_index = max(
        config["steps"] - img2img_active_steps,
        0,
    )
    control_shape = (
        config["batch"],
        config["control_channels"],
        config["height"],
        config["width"],
    )

    dalle_image_tokens = config["dalle_grid"] ** 2
    dalle_total_tokens = (
        config["dalle_text_tokens"] + dalle_image_tokens
    )

    report = {
        "prompt_token_count": len(prompt_tokens),
        "negative_token_count": len(negative_tokens),
        "text_condition_shape": (
            config["batch"],
            text_tokens,
            config["text_hidden"],
        ),
        "negative_condition_shape": (
            config["batch"],
            negative_text_tokens,
            config["text_hidden"],
        ),
        "latent_shape": z_shape,
        "latent_spatial_cells": latent_spatial_cells,
        "spatial_ratio": round(
            latent_spatial_cells
            / (config["height"] * config["width"]),
            6,
        ),
        "element_ratio": round(
            latent_elements / pixel_elements,
            6,
        ),
        "denoiser_forward_equivalents": denoiser_forward_equivalents,
        "cross_attention_score_cells_per_fullres_head_layer": (
            cross_attention_score_cells_per_fullres_head_layer
        ),
        "img2img_active_steps": img2img_active_steps,
        "img2img_start_index": img2img_start_index,
        "control_shape": control_shape,
        "dalle_total_tokens": dalle_total_tokens,
        "dalle_image_token_ratio": round(
            dalle_image_tokens / config["dalle_text_tokens"],
            3,
        ),
    }

    checks = {
        "latent_height_matches": (
            z_shape[2] * config["vae_scale"] >= config["height"]
        ),
        "latent_width_matches": (
            z_shape[3] * config["vae_scale"] >= config["width"]
        ),
        "denoiser_forward_equivalents_match_cfg_branches": (
            denoiser_forward_equivalents
            == config["steps"] * (2 if cfg_enabled else 1)
        ),
        "cross_attention_counts_conditions": (
            cross_attention_score_cells_per_fullres_head_layer
            == config["batch"]
            * config["steps"]
            * latent_spatial_cells
            * condition_tokens_per_step
        ),
        "img2img_start_index_in_range": (
            0 <= img2img_start_index <= config["steps"]
        ),
        "img2img_active_steps_in_range": (
            0 <= img2img_active_steps <= config["steps"]
        ),
        "latent_ratio_small": report["element_ratio"] < 0.05,
        "control_batch_matches": (
            control_shape[0] == config["batch"]
        ),
        "dalle_image_tokens_1024": dalle_image_tokens == 1024,
    }
    report["checks"] = checks
    return report


def expects_value_error(function):
    try:
        function()
    except (TypeError, ValueError):
        return True
    return False


config = {
    "prompt": (
        "a cinematic photo of a robot reading a book "
        "in a garden, natural light"
    ),
    "negative_prompt": "blurry low quality distorted hands watermark",
    "batch": 1,
    "height": 512,
    "width": 512,
    "vae_scale": 8,
    "latent_channels": 4,
    "steps": 30,
    "guidance_scale": 7.5,
    "denoising_strength": 0.55,
    "control_channels": 1,
    "special_tokens": 2,
    "max_text_tokens": 77,
    "text_hidden": 768,
    "dalle_grid": 32,
    "dalle_text_tokens": 16,
}

report = audit_text_to_image_pipeline(config)
for key, value in report.items():
    print(f"{key}={value}")

boundary_checks = {
    "zero_steps_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline({**config, "steps": 0})
    ),
    "invalid_strength_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "denoising_strength": 1.1}
        )
    ),
    "negative_guidance_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "guidance_scale": -1.0}
        )
    ),
    "non_finite_guidance_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "guidance_scale": float("nan")}
        )
    ),
    "non_finite_strength_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "denoising_strength": float("inf")}
        )
    ),
    "zero_latent_channels_rejected": expects_value_error(
        lambda: latent_shape(1, 512, 512, 8, 0)
    ),
    "non_string_prompt_rejected": expects_value_error(
        lambda: simple_tokenize(None)
    ),
    "empty_shape_rejected": expects_value_error(
        lambda: elem_count(())
    ),
    "non_integer_latent_height_rejected": expects_value_error(
        lambda: latent_shape(1, 512.0, 512, 8, 4)
    ),
    "boolean_shape_dimension_rejected": expects_value_error(
        lambda: elem_count((True, 2))
    ),
    "boolean_guidance_scale_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "guidance_scale": True}
        )
    ),
    "boolean_denoising_strength_rejected": expects_value_error(
        lambda: audit_text_to_image_pipeline(
            {**config, "denoising_strength": True}
        )
    ),
    "huge_integer_ceil_exact": (
        latent_shape(1, 10**500, 512, 8, 4)[2]
        == (10**500 + 7) // 8
    ),
}
assert all(report["checks"].values())
assert all(boundary_checks.values())
print(f"boundary_checks={boundary_checks}")
print(
    "all_checks_passed="
    f"{all(report['checks'].values()) and all(boundary_checks.values())}"
)
~~~

实际运行输出为：

~~~text
prompt_token_count=14
negative_token_count=6
text_condition_shape=(1, 16, 768)
negative_condition_shape=(1, 8, 768)
latent_shape=(1, 4, 64, 64)
latent_spatial_cells=4096
spatial_ratio=0.015625
element_ratio=0.020833
denoiser_forward_equivalents=60
cross_attention_score_cells_per_fullres_head_layer=2949120
img2img_active_steps=16
img2img_start_index=14
control_shape=(1, 1, 512, 512)
dalle_total_tokens=1040
dalle_image_token_ratio=64.0
checks={'latent_height_matches': True, 'latent_width_matches': True, 'denoiser_forward_equivalents_match_cfg_branches': True, 'cross_attention_counts_conditions': True, 'img2img_start_index_in_range': True, 'img2img_active_steps_in_range': True, 'latent_ratio_small': True, 'control_batch_matches': True, 'dalle_image_tokens_1024': True}
boundary_checks={'zero_steps_rejected': True, 'invalid_strength_rejected': True, 'negative_guidance_rejected': True, 'non_finite_guidance_rejected': True, 'non_finite_strength_rejected': True, 'zero_latent_channels_rejected': True, 'non_string_prompt_rejected': True, 'empty_shape_rejected': True, 'non_integer_latent_height_rejected': True, 'boolean_shape_dimension_rejected': True, 'boolean_guidance_scale_rejected': True, 'boolean_denoising_strength_rejected': True, 'huge_integer_ceil_exact': True}
all_checks_passed=True
~~~

这个结果只证明示例配置在形状和算术上自洽：

- 512×512、scale=8 时得到 4×64×64 的 latent；
- 30 步、正负条件各一次时有 60 个逐分支 denoiser forward-equivalents；具体函数调用数取决于是否把分支拼成 batch；
- CFG 开启时，逻辑 score-cell 数同时计入正向和负向条件，但这里只计一个 full-resolution query 网格、一个 head 和一个 layer；
- 32×32 的离散图像 token 网格有 1024 个 image tokens；
- 30×0.55 的教学映射得到 16 个活动步、列表起始索引 14；真实 timestep 仍需由目标 scheduler 的映射解释。

它不证明 prompt 一定被遵循，也不证明 ControlNet 真能保持姿态，更不证明生成内容安全。

## 7.15 练习：从组件到系统判断

1. 画出 Stable Diffusion 类系统的训练和推理数据流，并标明 VAE、text encoder、denoiser 和 scheduler 的责任。
2. 对 $1024\times768$、VAE scale 为 $8$、latent channel 为 $4$ 的输入，计算 latent shape 和元素比例。
3. 解释 latent scaling 为什么是 checkpoint 契约，而不是可有可无的常数。
4. 计算 latent token 数为 $4{,}096$、文本 token 数为 $77$、cross-attention 层数为 $8$、采样步数为 $30$ 时的累计 score-cell 数。
5. 推导 CFG 公式，并说明 positive、negative 和 empty condition 的差别。
6. 设计一个实验区分 text encoder 截断和 denoiser 不遵循 prompt。
7. 说明为什么相同 seed 跨 VAE、scheduler 或精度版本不一定可复现。
8. 为 image-to-image 设计三个 denoising strength 切片，分别描述应观察什么。
9. 写出 inpainting 中 mask=1 表示重绘区域时的 latent 混合公式。
10. 说明 ControlNet 条件图的 crop、resize 和坐标错位会怎样影响结果。
11. 计算 LoRA rank、alpha 和目标矩阵维度下的可训练参数量。
12. 比较早期 DALL·E 自回归 image token、DALL·E 2 prior-decoder 和 latent diffusion 的条件路径。
13. 解释为什么 FID 不能单独代表 prompt 遵循。
14. 设计一组同时评估文字、数量、空间关系、多样性和安全的 prompt suite。
15. 对一个生成失败记录 checkpoint、VAE、text encoder、scheduler、seed、steps、guidance 和硬件，并设计最小消融。
16. 计算一批请求的单位成功任务成本，并说明哪些失败不能进入成功分母。

## 7.16 资料入口与证据边界

1. Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models v2：<https://arxiv.org/abs/2112.10752v2>。支持 latent diffusion、VAE 压缩和条件 cross-attention 的公开研究路线。
2. Ramesh et al., Zero-Shot Text-to-Image Generation，早期 DALL·E v2：<https://arxiv.org/abs/2102.12092v2>。支持离散 image token 和自回归文生图路线。
3. Ramesh et al., Hierarchical Text-Conditional Image Generation with CLIP Latents，DALL·E 2 v1：<https://arxiv.org/abs/2204.06125v1>。支持 caption-conditioned CLIP-image prior 与以 image embedding、可选 caption 条件生成图像的 diffusion decoder。
4. Zhang et al., Adding Conditional Control to Text-to-Image Diffusion Models，ControlNet v1：<https://arxiv.org/abs/2302.05543v1>。支持冻结主干、zero convolution 和空间结构条件分支的论文设计。
5. Podell et al., SDXL v1：<https://arxiv.org/abs/2307.01952v1>；Diffusers v0.35.1 SDXL pipeline：<https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/stable_diffusion_xl>。分别支持论文中的第二文本编码器路线和该固定版本公开接口。
6. Esser et al., Scaling Rectified Flow Transformers for High-Resolution Image Synthesis v1（Stable Diffusion 3 / MM-DiT）：<https://arxiv.org/abs/2403.03206v1>。支持该论文的 rectified-flow Transformer 及分开模态权重、双向 token 信息流；实验结论绑定论文设置。
7. Peebles and Xie, Scalable Diffusion Models with Transformers v2：<https://arxiv.org/abs/2212.09748v2>。支持 DiT 作为 denoiser 主干的研究路线。
8. Hu et al., LoRA v2：<https://arxiv.org/abs/2106.09685v2>；Ruiz et al., DreamBooth v1：<https://arxiv.org/abs/2208.12242v1>；Diffusers v0.35.1 training overview：<https://huggingface.co/docs/diffusers/v0.35.1/en/training/overview>；LoRA loader API：<https://huggingface.co/docs/diffusers/v0.35.1/api/loaders/lora>。论文支持低秩参数更新和主体驱动微调两种不同概念；官方文档支持固定版本的 DreamBooth/LoRA 训练与加载接口。
9. Hugging Face Diffusers v0.35.1：Stable Diffusion text-to-image pipeline <https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/stable_diffusion/text2img>、img2img <https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/stable_diffusion/img2img>、inpainting <https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/inpaint>、ControlNet <https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/controlnet>。只支持对应版本的公开接口和示例行为。
10. OpenAI, DALL·E 3 System Card（2023-10-03）：<https://openai.com/index/dall-e-3-system-card/>；[System Card PDF](https://cdn.openai.com/papers/DALL_E_3_System_Card.pdf)。支持公开产品集成和安全评估描述，不是完整模型架构文档。
11. Heusel et al., FID 原论文 v6：<https://arxiv.org/abs/1706.08500v6>；Hessel et al., CLIPScore v3：<https://arxiv.org/abs/2104.08718v3>。CLIPScore 原研究对象是图像描述评估；迁移用于文生图时应视为图文兼容代理。
12. Huang et al., T2I-CompBench 会议版 v2：<https://arxiv.org/abs/2307.06350v2>；Ghosh et al., GenEval v1：<https://arxiv.org/abs/2310.11513v1>。分别提供组合属性/关系与对象级 prompt 对齐评估入口，具体分数绑定各自评估器和协议；T2I-CompBench++ 是后续不同版本，不在此处混称。
13. Ho and Salimans, Classifier-Free Diffusion Guidance v1：<https://arxiv.org/abs/2207.12598v1>。支持 CFG 的论文公式及训练条件丢弃机制；实现参数映射仍需按具体 pipeline 版本核对。
14. C2PA Technical Specification 2.5：<https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html>。§1.2–1.3 支持签名声明、内容绑定和防篡改验证的范围，并明确该规范不判断 provenance assertions 的价值或真实性。
15. Hugging Face Diffusers v0.43.0 release：<https://github.com/huggingface/diffusers/releases>，发布于 2026-11-12。本章以它确认查询时的当前版本；release notes 是版本入口，不是所有 pipeline 的共同架构说明。
16. Hugging Face Diffusers v0.43.0 当前接口文档：img2img <https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/img2img>、ControlNet <https://huggingface.co/docs/diffusers/v0.43.0/using-diffusers/controlnet>、LoRA <https://huggingface.co/docs/diffusers/v0.43.0/en/tutorials/using_peft_for_inference>。支持对应版本所公开的接口及示例行为；旧版固定源码引用仍用于解释其特定参数基线。
17. Hugging Face Diffusers [inpainting guide](https://huggingface.co/docs/diffusers/using-diffusers/inpaint)，访问日期 2026-12-02。该动态文档给出其 mask 的白色重绘、黑色保留约定；部署时应检查目标安装版本与 pipeline。
18. Hugging Face [Diffusion Course: Stable Diffusion pipeline components](https://huggingface.co/learn/diffusion-course/en/unit3/2)，以及 [Stable Diffusion engineering tutorial](https://huggingface.co/blog/stable_diffusion)。用于参考“先追组件、再组装 pipeline”的教学路径，不作为已证明的学习效果。
19. CompVis Stable Diffusion v1 inference configuration：<https://github.com/CompVis/stable-diffusion/blob/main/configs/stable-diffusion/v1-inference.yaml>。该配置显示 v1 的 `scale_factor=0.18215`、4 个 latent 通道和 cross-attention 条件；它只支持该仓库配置的例子，不是所有 checkpoint 的通用设置。

原始论文支持方法与论文实验，官方文档支持版本化 API，仓库支持特定 commit，指标论文支持评估设计。本章的 pipeline demo 只支持 shape、token 和成本算术，不能证明真实图像质量、prompt 遵循、版权合规或安全效果。

## 7.17 本章回顾

Stable Diffusion 类系统的核心不是一个神秘的“文生图网络”，而是一组模块契约：

~~~text
text encoder
    -> condition hidden states
VAE encoder or random latent
    -> noisy latent
denoiser + scheduler + CFG/control
    -> clean latent
VAE decoder
    -> image
~~~

VAE 决定像素和 latent 的转换，text encoder 决定 prompt 表示，denoiser 预测去噪参数，scheduler 决定采样轨迹，CFG 调整条件方向，ControlNet 等模块加入结构约束，inpainting 和 image-to-image 改变初始状态，LoRA 改变部分权重。

早期 DALL·E 的离散 image token 自回归路线、DALL·E 2 的 CLIP latent prior-decoder 路线和 latent diffusion 不是简单的版本号关系，而是不同的状态空间和条件组织方式。比较它们时，要比较训练目标、生成步骤、条件路径、成本和评估边界。

可靠的文生图判断必须同时查看 prompt 遵循、对象关系、文字可读性、编辑保持率、多样性、安全、延迟和单位成功任务成本。下一章将进入视频生成与 world model，讨论时间维度、帧间一致性、运动建模和视频评估。

## 本章面试题

**Q1：文生图系统要完成什么？Stable Diffusion 类系统由哪些模块组成？**
回答要点：输入文本/负提示/可选参考图、控制条件、分辨率/比例/seed/风格/安全和预算，输出符合条件且质量/安全可接受的图像/编辑结果；模块包括文本编码器/tokenizer、VAE/编码器/解码器、U-Net 或 DiT 去噪器、scheduler/sampler、CFG/条件注入、图像后处理/安全过滤/来源标注、缓存/队列/计费/审计。数据/模型/seed/步数/CFG/分辨率/采样器/版本/安全策略要记录；文本条件与生成/输出/安全分别评估，不能用模块名堆砌代替任务契约/失败/成本。

**Q2：Stable Diffusion 的 latent 空间、文本条件和去噪怎样串起来？**
回答要点：VAE 编码器把图像/初始 latent 压到低维 latent z（通道/下采样 f），文本经 tokenizer/文本 encoder 得到条件序列 c；去噪器在 z_t/t/c/CFG 下预测噪声/速度，scheduler 逐步更新 latent 到 z_0，VAE 解码为像素；文本条件可通过 cross-attention/U-Net/DiT 注入，CFG 混合条件/无条件预测；图像编辑/img2img 加噪/强度/mask 控制保留/变化区域。Latent 降低计算/显存/生成步数，但 VAE 重建/压缩丢小字/细节/纹理/颜色；latent 形状/通道/分辨率/patch/注意力/步数/CFG/VAE 版本影响质量/延迟/显存；教程/实现不同但数据流职责清晰。

**Q3：Latent diffusion 的显存/计算收益和 VAE 质量边界怎样算？**
回答要点：latent 下采样 f 后空间像素减少 f²，diffusion/attention 计算/显存显著降，但 VAE 编码/解码/文本编码/解码步数/KV/批/分辨率/CFG 仍占成本；latent shape = C_latent×(H/f)×(W/f)，patch/序列长度影响 attention O(N²) 或显存；VAE 压缩率/重建损失决定小字/线/纹理/颜色/细节可恢复性，压缩太强/解码器弱会丢信息且扩散不能恢复。需分别评估 VAE 重建与完整生成、分辨率/比例/裁剪/文字/身份/安全/延迟/显存；不能只看像素分辨率或模型参数量，实际资源按目标硬件/批/步数/采样器/精度测量。

**Q4：Text conditioning 与 cross-attention 怎样工作？prompt/token 长度/权重有什么限制？**
回答要点：文本 tokenizer/编码器把 prompt（+negative）变成 token 序列/embedding（长度/维度/池化/层选择），去噪器通过 cross-attention（或 adaLN/拼接）让每个图像 patch/位置查询文本条件；文本 token 截断/长度/顺序/权重/attention mask/池化/条件丢弃（CFG dropout）影响遵循。Prompt 太长被截断、token 化/unknown/拼写/语言/否定/数字/关系/多对象/属性绑定会失败；attention 图/权重不是完整因果/可解释证明；需要 prompt 模板/增强/重写/控制条件/负提示/验证，固定文本 encoder/version/tokenizer/padding/截断。文本条件还要与图像控制（姿态/深度）结合，不能把文本遵循高分当细粒度/文字/关系正确。

**Q5：Negative prompt 和 CFG 的数学直觉、收益和代价是什么？**
回答要点：CFG 在采样时用条件预测与无条件预测的差放大：ε_hat=ε_uncond + s(ε_cond-ε_uncond)，s>1 增强条件遵循，s=1 为条件预测；s 过高可能过饱和/伪影/多样性下降/真实感/安全/模式覆盖受损，低则文本遵循弱；CFG 训练时需条件 dropout 让同一模型可无条件/有条件预测。Negative prompt 通过把不需要的文本作为负条件/反向引导（具体实现不同）减少某些属性/风格/内容，但会误伤/过强/依赖模型/prompt/安全；不能替代安全过滤/数据/授权。要固定模型/step/sampler/seed/分辨率/CFG，扫 s 与负提示评估条件/质量/多样性/失败/延迟/成本；不是 s 越高/负提示越多越好。

**Q6：Seed、scheduler、步数、分辨率、模型版本怎样影响可复现和实验结论？**
回答要点：生成包含随机初始噪声/采样随机性/CFG/seed、scheduler 噪声调度/离散化、步数、分辨率/长宽比/裁剪、CFG、模型权重/VAE/文本 encoder/prompt/模板/精度/硬件/kernel/版本；固定 seed 只控制部分随机数，跨版本/GPU/优化/并行可能不完全一致。实验要记录模型/权重 hash/版本、VAE/text encoder、prompt/negative、seed、steps/scheduler/sampler、CFG、分辨率/裁剪/精度/批、后处理/安全/评分；比较不同模型/调度/步数时固定其他条件、多 seed/多提示/人工/自动指标、报告配置和失败；同 seed 同配置复现只能说明该条件，不代表所有随机/硬件/版本一致。

**Q7：Img2Img、Inpainting/Outpainting、ControlNet 和 LoRA 各自改变什么？DALL·E 路线比较？**
回答要点：img2img 对参考图加噪/强度控制保真与重绘；inpainting 用 mask 控制保留/重绘区域并重新编码/混合；outpainting 扩展画布/边界条件；ControlNet 用额外条件分支（边缘/深度/姿态/分割等）控制结构，需条件图/权重/模型版本；LoRA 用低秩增量适配风格/角色/域，训练/合并/权重/过拟合/授权/数据偏差。DALL·E 等路线可能用不同文本/图像表示、autoregressive/diffusion/混合架构/安全过滤，不能仅按品牌/架构名比较；应在相同 prompt/分辨率/预算/安全/人工/质量下评估，检查来源/授权/控制/编辑/一致性/失败。高控制/个性化涉及身份/版权/隐私/安全，需授权/水印/provenance/拒绝/审计。

**Q8：文生图/编辑系统怎样评估质量、安全、版权与 provenance？给机器人海报案例做审计？**
回答要点：评估至少分：图像质量/美学/多样性、文本条件遵循（对象/数量/属性/关系/文字）、空间/结构控制、身份/一致性、编辑/保真、安全/偏见/NSFW/暴力/隐私/版权/授权、来源/provenance/水印/元数据、人工/自动/任务成本/延迟。FID/CLIPScore 只是分布/图文相似代理，不能证明文本渲染/计数/事实/安全/授权；需按 prompt/属性/语言/分辨率/域/风险切片、反事实/换词/遮挡/控制/负提示/多 seed、人工抽检与安全评估；版权/肖像/声音/训练数据许可/输出再分发/水印/来源记录/审计/申诉/删除分别处理。机器人海报案例要固定 prompt/negative/seed/control/模型/step/CFG/分辨率/安全策略，验证主体/动作/文字/布局/控制/风格/原创/不侵权/来源，报告失败/不确定性/回退/人工与成本，不只看一张好看图。
