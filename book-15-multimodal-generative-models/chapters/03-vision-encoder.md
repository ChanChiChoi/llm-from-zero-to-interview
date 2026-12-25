# 第 3 章：Vision Encoder

多模态模型看到的不是图片文件，而是图片经过视觉编码器（vision encoder）转换后的表示。原始输入可能是一个形状为 $[B,3,H,W]$ 的像素张量；经过视觉编码器后，它可能变成一个全局向量，也可能变成 $[B,N,d_v]$ 的视觉词元（visual token）序列。后续的 CLIP（Contrastive Language–Image Pre-training，图文对比预训练）相似度计算、视觉语言模型（vision-language model，VLM）投影器（projector）、交叉注意力（cross-attention）或语言模型，都建立在这个转换结果上。

因此，vision encoder 不是一个可以随意替换的“前处理模块”。它决定了几个关键问题：

1. 图像中的空间结构是否仍然可定位。
2. 小文字和小物体是否在采样时保留下来。
3. 全局语义与局部细节如何分配表示容量。
4. 视觉 token 有多少，以及它们会占用多少上下文和显存。
5. 输出维度、token 顺序和位置坐标能否与下游模块匹配。
6. 预训练目标鼓励模型学习全局对齐、局部重建还是类别判别。

一个模型在低分辨率自然图片上检索效果很好，不代表它能读懂扫描合同；一个视觉塔输出了很多 token，也不代表这些 token 保留了正确的坐标关系。学习本章时，要始终把表示能力、输入契约和计算成本放在同一张图上。

本章沿着下面的数据流展开：

~~~text
像素与预处理
    -> 局部算子或图像块嵌入（patch embedding）
    -> 空间位置与视觉主干（卷积神经网络 CNN 或变换器 Transformer）
    -> 全局嵌入（global embedding）、patch token（图像块词元）或多层特征
    -> projector / 池化（pooling）/ cross-attention
    -> CLIP 检索、VLM 问答或结构化视觉任务
~~~

## 3.0 研究对象、资料层级与边界

### 3.0.1 本章讨论的核心问题

本章讨论视觉编码器在多模态系统中的表示与工程责任：

1. 卷积神经网络（CNN）如何利用局部感受野、权重共享和残差连接。
2. 视觉 Transformer（Vision Transformer，ViT）如何把图像切成 patch，并把 patch 变成 Transformer 词元（token）。
3. 无补边、显式补边（padding）、缩放（resize）和裁剪（crop）如何改变网格大小。
4. patch embedding 的权重形状、位置编码和 token 顺序。
5. 分类标记（class token，CLS token）、平均池化、注意力池化（attention pooling）和 patch tokens 的差异。
6. 多层视觉特征、层间语义和局部空间信息。
7. 分辨率、patch size、token 数、attention 成本和显存的关系。
8. CLIP、SigLIP（Sigmoid Loss for Language Image Pre-Training，sigmoid 图文预训练）、掩码自编码器（Masked Autoencoder，MAE）、DINOv3 等预训练目标对视觉表示的影响。
9. 视觉塔与 projector、语言模型（large language model，LLM）的隐藏维度（hidden size）和上下文预算的接口。
10. 光学字符识别（optical character recognition，OCR）、图表、小目标和空间关系为什么需要额外设计。

检测、分割、专用 OCR 模型、视频时序编码和完整 VLM 对话训练会在其他章节展开。本章会在边界处说明它们需要视觉编码器提供什么，但不会用一张架构图替代专门论证。

### 3.0.2 资料能证明什么

假设团队准备替换一个线上视觉塔，先要分清手上的资料分别能回答什么：论文通常解释方法与作者的实验，模型文档描述公开配置，固定版本源码才显示某条实现路径实际怎样预处理和组织张量；项目自己的验证集才回答目标业务是否可用。本章用下面的边界避免把其中一种材料当成全部答案：

| 资料 | 可以支持 | 不应直接推出 |
| --- | --- | --- |
| 残差网络（ResNet）、ViT、CLIP、SigLIP、MAE 等原始论文 | 论文提出的结构、目标和实验结果 | 任意产品版本的全部实现细节 |
| 官方代码和模型文档 | 特定实现的预处理、权重和张量接口 | 所有视觉塔都采用同样的 pooling 和位置编码 |
| 本章的教学代码 | 形状、算术和成本公式是否自洽 | 真实图片上的识别、OCR 或安全能力 |

例如，ViT 原论文支持“patch 序列可以由 Transformer 处理”这一机制命题；OpenAI CLIP 固定提交版本的 ViT 分支使用卷积图像块投影、分类标记嵌入（class embedding）和位置嵌入（position embedding），但同一仓库也包含 ResNet 分支。[ViT 原论文](https://arxiv.org/abs/2010.11929)、[CLIP 固定提交的 model.py](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py) 它们都不能证明新模型的私有视觉塔采用相同接口。

### 3.0.3 小白先建立一个直觉

可以把图片想成一张地图：

1. 像素是地图上的原始测量。
2. patch 是把地图切成小方格。
3. patch embedding 把每个方格翻译成向量。
4. 位置编码告诉模型每个方格在地图哪里。
5. Transformer 或 CNN 让局部方格交换信息。
6. 全局向量是整张地图的摘要，patch tokens 是带坐标的局部记录。

摘要适合回答“这是什么类型的图片”，局部记录才更可能支持“左上角表格第三行的数字是什么”。摘要和证据不是同一种输出。

### 3.0.4 专家要检查哪些契约

工程上至少要保存：

1. 输入通道顺序、颜色空间和数值范围。
2. resize、crop、padding 和插值方式。
3. patch size、网格高度和网格宽度。
4. 是否有 CLS token、其他特殊 token 或位置 token。
5. token 的行列顺序和坐标映射。
6. 视觉隐藏维度（hidden size）、投影维度和数据类型（dtype）。
7. 选用的层、pooling 方式和输出 token 数。
8. 视觉塔的权重版本与预训练目标。

只记录一个模型名称不足以复现视觉输入。相同的权重配上不同的裁剪和归一化，可能产生完全不同的 embedding。

## 3.1 从像素到视觉表示

### 3.1.1 原始张量的形状

图片文件解码后，程序会把每个像素的红、绿、蓝数值整理成三个二维通道。比如一张 $224\times224$ 的图片，作为一个样本送入模型时，通常会先组成批量大小为 $1$ 的输入；张量四个轴依次表示图片数、颜色通道、高度和宽度。一般情况下，单张图片和一个 batch 的形状分别写成：

~~~math
X\in\mathbb{R}^{C\times H\times W},\qquad C=3,
\qquad
X_{\mathrm{batch}}\in\mathbb{R}^{B\times C\times H\times W}.
~~~

这里 $B$ 是一次送入模型的图片数，$C$ 是颜色通道数，$H$ 和 $W$ 是进入视觉塔的高度和宽度。实际输入可以是 $[1,3,224,224]$，但 $H$ 和 $W$ 不一定等于用户上传文件的原始尺寸：预处理可能先按比例缩放，再中心裁剪、边缘填充或切成多个窗口。

经过视觉塔后，同一批图片可能得到三种不同出口。图片检索通常需要每张图一个固定长度的全局向量；VLM 问答、OCR 和定位通常还需要保留多个空间位置；检测或分割还可能使用多层特征图。把 batch 数记作 $B$、全局向量宽度记作 $d_g$、空间位置数记作 $N$、每个位置的通道宽度记作 $d_v$。如果输出多层特征，$\ell$ 表示其中一个层级，$C_\ell,H_\ell,W_\ell$ 是该层的通道数、高度和宽度；这些输出可以写成：

~~~math
g\in\mathbb{R}^{B\times d_g},\qquad
Z\in\mathbb{R}^{B\times N\times d_v},\qquad
F_{\ell}\in\mathbb{R}^{B\times C_{\ell}\times H_{\ell}\times W_{\ell}}.
~~~

选择哪一种输出，不是代码风格问题，而是任务需求问题。检索通常可以使用 $g$；图文对话、OCR 和定位通常需要 $Z$ 或多尺度特征。

### 3.1.2 表示不是原图的无损副本

如果一张 $224\times224$ 的 RGB 图片使用图像块尺寸（patch size）16，单纯的 patch 数是：

~~~math
N=\frac{224}{16}\times\frac{224}{16}=14\times14=196.
~~~

后续每个 token 可以有 768 或 1024 个通道，但 token 数仍然只有 196。模型不可能把所有像素细节以互不压缩的方式逐项传给语言模型。它学习的是对目标任务有用的表示。

这种压缩带来取舍：

1. 低分辨率减少计算，却可能吞掉小字。
2. 大 patch 减少 token，却让一个 token 覆盖更大的空间区域。
3. 全局 pooling 便宜，却可能模糊多个对象的关系。
4. 保留 patch tokens 能支持空间任务，却增加后续 attention 成本。

所以“视觉编码器输出了 embedding”不是完整描述，必须说明 embedding 是否全局、是否保留空间顺序、来自哪一层以及对应多少输入像素。

### 3.1.3 视觉主干的两种基本路线

CNN 通过局部卷积逐层扩大感受野，天然保留网格结构；ViT 先把图像变成 token，再用自注意力（self-attention）进行跨位置交互。两者都可以输出全局和局部特征，但它们的归纳偏置、成本曲线和预训练方式不同。

可以用一个问题区分两条路线：

~~~text
模型在最初阶段如何知道相邻像素有空间关系？
~~~

CNN 把局部卷积和权重共享直接写进结构；ViT 把 patch 作为序列元素，再用位置编码和 attention 学习或利用空间关系。大规模数据可以弥补一部分 ViT 的先验不足，但不代表位置和分辨率契约可以省略。

## 3.2 CNN：局部归纳偏置与层级特征

### 3.2.1 卷积的计算

先把卷积想成一个会滑动的小窗口。以 3×3 卷积核为例，它每次查看图像中的一个 3×3 邻域，把邻域内像素按一组权重加权求和，再加偏置，得到输出图上的一个值；窗口移动到其他位置时，同一组权重会继续复用。RGB 图片有三个输入通道，每个输出值要把三个通道的贡献都合起来。

公式里的 $b$ 是批次索引，$c$ 是输入通道，$o$ 是输出通道，$h,w$ 是输出位置，$u,v$ 是卷积核内的位置。$C_{\mathrm{in}}$ 表示输入通道数，$K_h,K_w$ 是卷积核的高和宽，$s$ 是步幅（stride），$p$ 是边界填充（padding），$d$ 是膨胀率（dilation），$b_o$ 是输出通道 $o$ 的偏置。按深度学习框架常见的互相关约定（卷积核不翻转），一个输出值可以写成：

~~~math
Y_{b,o,h,w}
=\left(
\sum_{c=1}^{C_{\mathrm{in}}}
\sum_{u=0}^{K_h-1}
\sum_{v=0}^{K_w-1}
K_{o,c,u,v}\,
X_{b,c,h\,s-p+u\,d,w\,s-p+v\,d}
\right)+b_o.
~~~

卷积窗口对应的输入位置为 $h'=h\,s-p+u\,d$ 和 $w'=w\,s-p+v\,d$。越出输入边界的元素按零处理；偏置只在所有输入通道和卷积窗口求和后加一次。分组卷积会限制每组可连接的输入通道，需要相应调整求和范围。

不用背下标也能记住它的工程含义：局部窗口决定每次看多大一块，stride 决定窗口移动多远，padding 决定边缘如何处理；同一组权重会在不同位置重复使用。卷积的权重共享带来两个重要性质：

1. 一个边缘检测模式可以在图片不同位置复用。
2. 局部邻域在网络早期被优先建模。

这就是 CNN 的局部归纳偏置。它不是“模型知道所有物体”，而是结构先假设局部邻域有价值。

### 3.2.2 输出尺寸与 stride

先看一个尺寸例子：输入边长为 $224$，卷积核大小为 $3$，padding 为 $1$，stride 为 $2$，dilation 为 $1$，输出边长是 $112$。也就是说，窗口每次跨两格，输出网格每一维大约减半。一般情况下，单个空间维度的输出大小按下面公式计算：

~~~math
H_{\mathrm{out}}
=\left\lfloor
\frac{H+2p-d(K-1)-1}{s}+1
\right\rfloor,
~~~

其中 $H$ 是输入尺寸，$p$ 是 padding，$K$ 是卷积核大小，$s$ 是 stride，$d$ 是 dilation；这些参数已在前一节定义。宽度方向使用同样公式。

这个公式说明，视觉特征图的空间尺寸不是由模型名称决定的，而是由卷积配置和输入尺寸共同决定的。PyTorch 2.15 的 `Conv2d` 文档也按 kernel size、stride、padding 和 dilation 给出同一类输出尺寸计算，并说明其底层采用互相关约定。[PyTorch 2.15 Conv2d 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html) stride 越大，空间分辨率下降越快；连续下采样可以降低后续计算，却会损失小目标定位精度。

### 3.2.3 感受野

如果一个输出单元依赖输入中的一块区域，这块区域称为它的感受野。举个简单例子：连续使用两个 stride=1 的 3×3 卷积，第一个输出会看到输入中的 3×3 区域，第二个输出会间接看到 5×5 区域。卷积层越深，单个输出通常能汇总更大的输入范围。

要精确计算，可以同时跟踪相邻输出点在原图上的间隔 $j_l$ 这个跳距，以及单个输出覆盖的输入宽度 $r_l$ 这个感受野。对一维简化情况，若第 $l$ 层卷积核大小为 $k_l$、步幅为 $s_l$，递推关系是：

~~~math
j_l=j_{l-1}s_l,\qquad
r_l=r_{l-1}+(k_l-1)j_{l-1},
~~~

初始 $j_0=1$、$r_0=1$。这个递推有两个工程含义：

1. 早期层更适合局部纹理和边缘。
2. 深层单元覆盖更大的输入区域，语义更强但空间精度更粗。

不能只看最后一层的通道数判断它是否适合 OCR；还要看最后一层的空间步幅和小文字在输入中占多少像素。

### 3.2.4 残差连接

普通网络层要学习“下一层应该是什么”。残差块换了一个更容易理解的问题：已有输入先原样通过，当前层只负责计算需要补上的变化量；如果不需要变化，变化量可以接近零。ResNet 的核心形式是：

~~~math
h_{l+1}=h_l+F_l(h_l).
~~~

残差块让网络学习相对输入的增量，而不是每一层都从零学习完整变换。反向传播时，恒等路径为梯度提供了直接通道，有助于训练更深的网络；这是 ResNet 原论文提出的残差学习路线。[ResNet 原论文](https://arxiv.org/abs/1512.03385)

残差连接并不会自动增加分辨率，也不会自动保留 OCR 细节。它解决的是优化和表示变换的组织方式，空间下采样仍由 stride、pooling 和具体 block 决定。

### 3.2.5 CNN 的多尺度输出

检测、分割和文档布局任务常从 CNN 的不同阶段（stage）取特征：

~~~text
stage_1: 高分辨率、低层纹理
stage_2: 较高分辨率、局部形状
stage_3: 中等分辨率、部件语义
stage_4: 低分辨率、全局语义
~~~

这类特征金字塔（feature pyramid）的价值是同时保留不同尺度的信息。一个只输出最终全局池化（global pooling）向量的 CNN，可能很适合分类，却不适合直接预测细粒度坐标。

### 3.2.6 CNN 与 ViT 的比较边界

不能把“CNN 局部、ViT 全局”说成绝对结论。深层 CNN 也可以拥有很大的感受野，ViT 也依赖 patch 划分和位置表示。更准确的比较是：

1. CNN 在结构中直接编码局部性和权重共享。
2. ViT 把局部块离散成 token，再让 attention 建立跨块关系。
3. CNN 的空间计算通常随 feature map 面积线性增长。
4. 全局 ViT attention 的 token 交互通常带有平方项。
5. 层级 ViT、窗口 attention 和混合架构会改变这些成本关系。

模型选择要绑定输入尺寸、目标任务和硬件，而不是只比较论文中的参数量。

## 3.3 ViT：把图像变成 patch 序列

### 3.3.1 Patch 网格的三种口径

设输入高度 $H$、宽度 $W$、图像块尺寸（patch size）$P$。工程中常见三种口径：

1. 先 resize 或 crop 到 H、W 都能被 P 整除。
2. 显式 padding 到完整网格。
3. 不 padding，直接使用 stride=P 的卷积，舍弃边缘不足一个 patch 的区域。

先看一个会产生差异的输入：图片是 $225\times225$，patch size 是 $14$。要补齐到完整网格，就需要 $17\times17=289$ 个 patch；不补齐、只取完整 patch，则是 $16\times16=256$ 个 patch。少掉的 $33$ 个 patch 来自图片边缘不够一个完整 patch 的区域。这两种口径都合理，但 token 数不能混用。

对任意输入，完整网格会分别按高度和宽度向上取整：

~~~math
N_h=\left\lceil\frac{H}{P}\right\rceil,\qquad
N_w=\left\lceil\frac{W}{P}\right\rceil,\qquad
N=N_hN_w.
~~~

如果使用不补边的 stride=P 卷积，则只保留完整 patch，网格大小按向下取整计算：

~~~math
N_h=\left\lfloor\frac{H-P}{P}\right\rfloor+1,\qquad
N_w=\left\lfloor\frac{W-P}{P}\right\rfloor+1.
~~~

模型卡、图像处理器（processor）和实际代码决定了最终口径；报告 token 预算时应把口径写清楚。

### 3.3.2 Patch 是什么

把一张 $224\times224$ 的 RGB 图片按 $16\times16$ 切块，会得到 $14\times14=196$ 个 patch。每个 patch 含有 $3\times16\times16=768$ 个颜色数值。ViT 原论文把每个 patch 变成一个视觉 token，再把这些 token 交给 Transformer；投影这一步把像素数值变成主干需要的向量宽度，语义由后续主干和训练目标共同塑造。[ViT 原论文](https://arxiv.org/abs/2010.11929)

对一般的输入，一个 patch 的原始形状是：

~~~math
p_i\in\mathbb{R}^{C\times P\times P}.
~~~

把 patch 展平成一列后，它就是一个长度为 $CP^2$ 的向量：

~~~math
\mathrm{vec}(p_i)\in\mathbb{R}^{CP^2}.
~~~

随后用同一个线性投影把每个 patch 映射到视觉主干需要的宽度：

~~~math
z_i=\mathrm{vec}(p_i)W_e+b_e,
\qquad
W_e\in\mathbb{R}^{CP^2\times d_v}.
~~~

其中 $z_i$ 是第 $i$ 个视觉 token，$d_v$ 是视觉主干的隐藏维度（hidden size）。

### 3.3.3 二维卷积（Conv2d）是批量 patch 投影

逐个 patch 调用线性层会重复做许多小操作。实际实现可以把同一个投影写成 `kernel_size=P, stride=P` 的 Conv2d，一次性扫过整张图片；每个输出位置对应一个 patch token。

以 RGB、patch size 为 $14$、隐藏宽度为 $1024$ 的教学设定为例，每个 patch 的 $3\times14\times14=588$ 个输入数值被映射成 $1024$ 个输出数值。若带 bias，这层有 $588\times1024+1024=603136$ 个参数。对应的 Conv2d 参数是：

~~~text
Conv2d(
    in_channels=3,
    out_channels=1024,
    kernel_size=14,
    stride=14,
    bias=True,
)
~~~

卷积权重形状为：

~~~math
W_{\mathrm{conv}}\in\mathbb{R}^{d_v\times C\times P\times P}.
~~~

这与对每个 patch 单独使用线性层的参数量相同。一般情况下，如果带 bias，参数数量为：

~~~math
P_{\mathrm{embed}}
=d_vCP^2+d_v
~~~

最后一项是 bias。卷积实现的优势是直接在整张图片上并行计算，不需要先在 Python 中逐块切片。$603136$ 这个数字只计算 patch embedding，不包括视觉主干。

### 3.3.4 Token 顺序就是空间契约

空间顺序可以先用一个 2×2 网格理解：按行优先展开时，左上、右上、左下、右下的 patch 编号依次是 0、1、2、3。这个顺序让每个 token 都能映射回唯一网格位置。

一般情况下，若 patch 网格为 $N_h\times N_w$，序号 $i$ 对应的行和列是：

~~~math
\mathrm{row}(i)=\left\lfloor\frac{i}{N_w}\right\rfloor,\qquad
\mathrm{col}(i)=i\bmod N_w.
~~~

如果第 0 个 token 是 CLS，那么 patch token 的序号应使用 $i-1$ 后再映射坐标。下游模块如果假设列优先、加入了特殊 token 或删除了某些 patch，坐标就会错位。

对一个 patch token，中心坐标可以近似写成：

~~~math
x_i=\left(\mathrm{col}(i)+\frac{1}{2}\right)P,\qquad
y_i=\left(\mathrm{row}(i)+\frac{1}{2}\right)P.
~~~

这只是规则网格的几何中心，不是模型真正关注的像素区域。它仍然是建立区域定位（grounding）、裁剪回原图和调试 token 顺序的必要索引。

如果输入为了形成完整网格而做了 padding，这个中心坐标首先属于“补齐后的输入画布”。要映射回原图，还需要保存 padding 的左、上偏移以及 resize 比例；不能把 `(x_i,y_i)` 直接当作原始文件坐标。切块输入还要再加上 tile 在原图中的 offset。

### 3.3.5 加入 CLS 与位置表示

如果任务需要整张图片的摘要，可以在 patch 序列最前面放一个可学习的分类标记（class token，简称 CLS token）。模型会让这个位置通过 attention 汇总 patch 信息；CLS 和每个 patch 位置都要加上对应的位置表示。初始序列可以写成：

~~~math
X_0=
[x_{\mathrm{cls}};z_1;\ldots;z_N]
+E_{\mathrm{pos}},
~~~

其中 $E_{\mathrm{pos}}$ 的形状必须与序列长度和隐藏维度匹配：

~~~math
E_{\mathrm{pos}}\in\mathbb{R}^{(N+1)\times d_v}.
~~~

位置表示的责任是让模型区分“同一个视觉 token 出现在左上角”和“出现在右下角”。常见实现包括：

1. 学习的绝对位置 embedding。
2. 二维分解或二维插值的位置 embedding。
3. 相对位置偏置。
4. 旋转或其他 attention 内位置表示。

不同位置方案的外推行为不同。以 $P=14$ 为例，输入边长为 $224$ 时对应 $16\times16$ patch 网格，带 CLS 的位置表有 $257$ 行；输入边长为 $336$ 时对应 $24\times24$ 网格，需要 $577$ 行。将前一张位置表用于后一网格，通常需要把二维 patch 位置表插值到 $24\times24$，或由模型专门支持动态分辨率。OpenAI CLIP 固定 revision 的 ViT 分支按 `input_resolution // patch_size` 创建带 CLS 的位置表，并在前向时直接相加；该分支没有在这段路径中自动插值位置表。[固定 revision 的 model.py](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py) 这只是该实现的接口约束，不能推广到其他视觉塔。

### 3.3.6 ViT 主干的形状

忽略 batch 之外的实现细节，一个 Transformer encoder block 保持：

~~~math
X_l\in\mathbb{R}^{B\times L\times d_v}
\quad\longrightarrow\quad
X_{l+1}\in\mathbb{R}^{B\times L\times d_v},
~~~

其中 L=N 或 N+1。self-attention 在 token 之间交换信息，MLP 在每个 token 内进行通道变换。除非使用层级结构或 token merging，序列长度通常保持不变。

## 3.4 全局向量、Patch Tokens 与多层特征

### 3.4.1 CLS token

假设一张图片拆成 $196$ 个 patch，模型会在它们前面再放一个可学习的 CLS 位置。经过 Transformer 后，工程上可以只读取这个位置的输出作为整图表示；它之所以能代表整图，是因为这个位置在各层 attention 中与 patch 表示交换了信息：

~~~math
g=x_{\mathrm{cls}}^{(L)}.
~~~

它的优点是输出固定长度，适合分类和图文对齐；它的风险是细粒度空间信息被压缩进一个向量，后续很难可靠恢复某个小区域的文字。

### 3.4.2 平均池化与 attention pooling

如果视觉塔输出很多 patch vectors，但下游只需要一个整图表示，可以把它们合成一个向量。先看两个二维教学向量：$[1,0]$ 和 $[0,1]$。平均池化得到 $[0.5,0.5]$；若一个已训练的 attention pooling 给它们的权重分别是 $0.9$ 和 $0.1$，结果就是 $[0.9,0.1]$。这不是实际模型的测量值，只展示两种汇总规则的差别：平均池化给每个 patch 相同权重，attention pooling 则能改变各 patch 对摘要的贡献。平均池化可写成：

~~~math
g=\frac{1}{N}\sum_{i=1}^{N}z_i^{(L)}.
~~~

attention pooling 用一组权重聚合这些 patch：

~~~math
g=\sum_{i=1}^{N}a_i z_i^{(L)},\qquad
\sum_i a_i=1.
~~~

不同 pooling 会改变图文 embedding 的统计分布。加载一个公开视觉塔时，不能只取最后一个 token 就假设等价于原模型的 image embedding。

### 3.4.3 Patch tokens

如果任务要回答“哪个区域里写了什么”，只保留一个整图摘要会丢掉区域对应关系。VLM 因此常保留每个 patch 的表示和网格顺序：

~~~math
Z=\left[z_1^{(L)},\ldots,z_N^{(L)}\right]
\in\mathbb{R}^{B\times N\times d_v}.
~~~

Patch tokens 保留网格顺序，可以被 projector 转换后插入语言模型的多模态序列：

~~~math
Y=ZW_p+b_p,\qquad
Y\in\mathbb{R}^{B\times N\times d_l}.
~~~

projector 改变通道维，不会凭空增加已经在视觉塔中丢失的像素细节。若 N 个 token 在输入阶段已经合并成 64 个，projector 不会把它们还原成 576 个独立区域。

### 3.4.4 多层特征

视觉主干的不同层通常有不同的表示倾向：

| 层级 | 常见信息 | 适合问题 |
| --- | --- | --- |
| 浅层 | 边缘、纹理、颜色和局部模式 | 低级视觉与细节 |
| 中层 | 部件、形状和局部组合 | 图表、区域和细粒度属性 |
| 深层 | 全局对象和语义关系 | 检索、分类和描述 |

这不是严格的定律。训练目标、架构、输入分辨率和 pooling 都会改变层间差异。选择某一层时应使用任务验证集和反事实样本，而不是只因为“最后一层语义最强”就丢掉中间层。

一个具体的多层接入例子是 Qwen3-VL 报告中的 DeepStack：作者描述将多个 ViT 层级特征用于加强视觉—语言对齐。[Qwen3-VL 技术报告 v2](https://arxiv.org/abs/2511.21631v2) 这说明某些架构会在输出最终层之前就使用中间视觉特征；它是该模型的设计说明，不证明所有 VLM 都需要多层注入，也不单独证明任务效果。

### 3.4.5 全局与局部的系统分工

一个高效的系统可以把不同表示放到不同阶段：

~~~text
global embedding -> 便宜召回与粗分类
patch tokens    -> 少量候选的细粒度问答
OCR / regions   -> 字段、坐标和引用验证
~~~

这样做的前提是召回阶段不能漏掉真正相关的候选。如果全局 embedding 对小字完全不敏感，后续再强的 OCR 也没有候选页面可处理。因此粗召回和精确验证应分别评估。

## 3.5 位置、分辨率与 token 预算

### 3.5.1 Token 数按面积增长

先用 patch size 为 $14$ 的补齐网格比较三种教学输入：$224\times224$ 有 $256$ 个 patch，$336\times336$ 有 $576$ 个 patch，$448\times448$ 有 $1024$ 个 patch。边长从 $224$ 加倍到 $448$，patch 数变成 $4$ 倍。一般来说，完整网格按高度和宽度分别向上取整：

~~~math
N=
\left\lceil\frac{H}{P}\right\rceil
\left\lceil\frac{W}{P}\right\rceil.
~~~

如果高度和宽度分别放大 $r$ 倍，token 数 $N$ 大约放大 $r^2$ 倍。下面列出上面三个输入对应的网格：

- $224\times224\rightarrow16\times16=256$ 个 patch。
- $336\times336\rightarrow24\times24=576$ 个 patch。
- $448\times448\rightarrow32\times32=1024$ 个 patch。

若模型使用无 padding 并且输入尺寸不能整除 P，上表要改成 floor 公式。工程报告必须注明是补齐网格还是卷积有效区域。

### 3.5.2 Attention 与 MLP 成本

全局 attention 中，每个 token 都要和序列里的每个 token 计算相关性。若序列里只有 $4$ 个 token，就要形成 $4\times4=16$ 个分数；长度为 $L$ 时，单个样本、单个 head 的分数矩阵有：

~~~math
M_{\mathrm{score}}=L^2.
~~~

若批大小（batch size）为 $B$、注意力头数为 $h$，所有样本和 head 的分数矩阵合计约有 $BhL^2$ 个元素；这是分数张量的逻辑元素数，不等于每个实现都会实际存下完整矩阵。PyTorch 2.15 的 scaled dot product attention 会根据输入和后端选择实现，其中包括优化 kernel，因此要把逻辑分数数量与实际显存分配区分开。[PyTorch 2.15 scaled dot product attention 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) 包含所有 head 后，$QK^\top$ 和注意力值聚合（attention value）两次主要乘法的计算量仍可按隐藏维度 $d_v$ 写成：

~~~math
C_{\mathrm{attn}}\propto L^2d_v.
~~~

Transformer 多层感知机（MLP）的计算量更接近：

~~~math
C_{\mathrm{mlp}}\propto Ld_vd_{\mathrm{ff}}.
~~~

因此在高分辨率视觉塔中，自注意力的平方项会成为重要成本来源，但实际瓶颈仍取决于注意力头数、MLP 宽度、卷积核/attention kernel、融合后端（fused backend）、显存带宽和批大小。公式用于量级判断，不是硬件吞吐承诺。

### 3.5.3 为什么分辨率放大很贵

把输入边长从 $224$ 加倍到 $448$，并使用 patch size 为 $14$ 的补齐网格：patch 数从 $256$ 增到 $1024$，带 CLS 后序列长度从 $257$ 增到 $1025$。每个 head 的 attention score cells 从 $66049$ 增到 $1050625$，约为 $15.9$ 倍。边长加倍带来的不是 $2$ 倍 attention 交互，而是接近 $16$ 倍。

一般地，若 $H$、$W$ 分别放大 $r$ 倍：

~~~math
N'\approx r^2N,\qquad
M'_{\mathrm{score}}\approx r^4M_{\mathrm{score}}.
~~~

若把视觉 token 继续送入 LLM，语言模型的提示词预填充（prefill）也会增加；视觉塔和语言主干的成本不能只看其中一层。

### 3.5.4 视觉 token 进入多模态上下文

若文本 token 数为 $T_{\mathrm{text}}$、视觉 token 数为 $N_{\mathrm{vis}}$、额外特殊 token 数为 $T_{\mathrm{extra}}$，则：

~~~math
T_{\mathrm{context}}
=T_{\mathrm{text}}+N_{\mathrm{vis}}+T_{\mathrm{extra}}.
~~~

如果有多张图片或多个裁剪：

~~~math
N_{\mathrm{vis}}
=\sum_{m=1}^{M}N_m.
~~~

视觉 token 预算必须和回答长度、键值缓存（KV cache）、batch 并发一起估算。一个 1024 token 的单图看似不大，但在 32 张图片、长文本和高并发场景中会迅速成为上下文瓶颈。

### 3.5.5 高分辨率的工程策略

常见策略及其信息损失不同：

1. 动态 resize：按图片内容选择输入尺寸，可以少处理简单图片；不同输入尺寸会带来不同 token 数和计算量，服务延迟分布要用目标流量实测。
2. 切块（tiling）：保留局部细节，却需要合并跨块坐标和重复边缘。
3. 多尺度编码：同时看缩略图和局部裁剪，成本较高但更完整。
4. 词元合并（token merging）：合并相似 token，便宜但可能合并掉小目标。
5. 词元剪枝（token pruning）：保留模型认为重要的 token，风险是重要性判断本身可能漏掉证据。
6. 先 OCR/检测再局部编码：适合文档，流水线更复杂。

任何压缩都应绑定评估切片。对图像描述，合并背景 token 可能没有影响；对金额、车牌和表格，恰恰是低频小区域最重要。

### 3.5.6 位置编码的分辨率迁移

如果位置嵌入（position embedding）是固定长度 $L_0$，而目标网格长度是 $L_1$，就不能直接相加。常见处理包括：

1. 将二维位置表恢复成网格后做二维插值。
2. 使用相对位置或可外推的位置机制。
3. 在预训练阶段覆盖多种分辨率。
4. 重新训练适配新网格的参数。

插值只改变位置参数，不会补回原始训练中没有见过的细粒度视觉模式。位置迁移通过不代表新分辨率上的 OCR 能力也通过。

## 3.6 预训练目标与视觉塔的能力

### 3.6.1 监督分类预训练

监督分类训练会告诉模型每张图片的正确类别。例如一张狗的照片被标为 `dog`，训练就会提高模型给正确类别的概率。对第 $i$ 张图片，$x_i$ 表示图片，$y_i$ 表示人工给出的正确类别，$p(y_i\mid x_i)$ 表示模型给这个类别的概率；$B$ 是一次训练里图片的数量。交叉熵用这些正确类别的概率衡量预测偏差：

~~~math
L_{\mathrm{cls}}
=-\frac{1}{B}\sum_{i=1}^{B}
\log p(y_i\mid x_i).
~~~

它会鼓励表示区分标注类别。优点是任务目标明确，缺点是类别空间受限，且标签粒度由数据集决定。

### 3.6.2 图文对齐预训练

CLIP 风格目标让图像和文本进入共享空间。视觉塔因此学到与自然语言概念相关的全局特征，适合检索和零样本（zero-shot）分类。[CLIP 原论文](https://arxiv.org/abs/2103.00020) 它不自动提供像素到词语的精确对应，也不保证小字号文字能被解码。

### 3.6.3 Sigmoid 配对目标

CLIP 风格目标会在一个 batch 的候选之间做 softmax 比较；SigLIP 则把每个图文对单独看成“匹配”或“不匹配”。例如，狗的图片配上“狗在草地上跑”是正配对，配上“桌上的咖啡杯”是负配对。对每个图文位置 $(i,j)$，$s_{ij}$ 表示经过缩放并可含偏置的匹配分数，$y_{ij}$ 表示正负标签，分别取 $+1$ 或 $-1$；$\sigma$ 是把分数映射到 $0$ 与 $1$ 之间的 sigmoid 函数，$M$ 是参与计算的图文配对数。对这些配对求平均，可以把这种目标抽象为下面的形式。[SigLIP 原论文](https://arxiv.org/abs/2303.15343)

~~~math
L_{\mathrm{sigmoid}}
=-\frac{1}{M}
\sum_{(i,j)}
\log\sigma\left(y_{ij}\,s_{ij}\right),
\qquad y_{ij}\in\{-1,+1\}.
~~~

损失会推动正、负配对的分数朝相反方向变化。不同实现会对负配对采样、权重和标签组织做具体设计；这个公式用于说明目标形态，不代表所有实现细节。本章只借此说明：视觉塔的训练目标会影响它如何组织共享空间，不能因为都叫图像编码器（image encoder）就假设特征可直接互换。

### 3.6.4 重建和掩码预训练

MAE 等方法随机遮挡图像 patch，由编码器处理可见 patch，再由解码器根据编码重建被遮挡区域。[MAE 原论文](https://arxiv.org/abs/2111.06377) 这种目标直接利用视觉结构学习表示，但与图文对齐不同；一个 MAE 预训练的视觉塔可能在视觉迁移上很强，却未必已经位于适合文字相似度的共享空间。

因此下游接入 CLIP 或 VLM 时要确认：

1. 视觉塔是否已经和语言对齐。
2. 是否需要额外 projection 或对齐训练。
3. 取哪个层、哪种 pooling。
4. 预处理和输入分辨率是否匹配。

DINOv3 是不依赖人工类别标签训练视觉表示的一个例子。作者观察到，训练继续进行时，局部 patch 之间的相似关系可能变得不稳定，密集预测任务会受影响；全局表示能力和局部特征质量不能用同一个指标代替。为此，DINOv3 使用 Gram anchoring，让当前模型各 patch 之间的相似度矩阵接近较早教师模型的矩阵，尽量保住“哪些局部区域彼此相似”，而不强迫每个特征向量原样不动。论文还单独描述了高分辨率适配和文本对齐阶段。[DINOv3 论文 v1](https://arxiv.org/abs/2508.10104v1) 对工程选型有用的结论是：全局检索指标好，不代表局部 OCR、定位或分割也好；Gram anchoring 是该训练方案中的办法，不是所有视觉塔都要加的通用项，也不等于本地已经复现论文结果。

### 3.6.5 冻结与微调

VLM 项目可以按需要决定哪些模块保持冻结、哪些模块更新。下面是常见的训练范围组合，不代表所有模型都按固定三阶段顺序训练：

1. 冻结视觉塔和语言模型，只训练 projector。
2. 冻结视觉塔，训练 projector 和语言模型。
3. 冻结语言模型，微调视觉塔后几层和 projector。
4. 使用较低学习率联合微调视觉塔、projector 和语言模型。

例如，LLaVA 论文先冻结视觉塔和语言模型、只训练投影层；后续仍冻结视觉塔，联合更新投影层和语言模型。这只是该论文的训练配方，不是所有 VLM 的规定流程。[LLaVA 原论文](https://arxiv.org/abs/2304.08485) 冻结参数可以降低要更新的参数量并保留原模型的一部分能力，代价是适应领域图像或 OCR 的空间有限；联合微调适应性可能更强，但需要留意原有能力退化和过拟合。选哪种范围，要用目标任务和原有对齐任务一起验证。

## 3.7 预处理是视觉编码器的输入契约

### 3.7.1 Resize、crop 与 padding

同一张 $1200\times800$ 的原图可以经过不同处理，形成不同模型输入：

- shortest-edge resize 后做 center crop，得到 $224\times224$。
- 保持比例缩放后做 padding，得到 $336\times336$。
- 切成多个局部窗口，得到若干个 $336\times336$ 的 tile。

中心裁剪可能切掉边缘文字，padding 可能改变背景分布，切块会产生多个局部坐标。输入尺寸相同不意味着预处理相同。

### 3.7.2 数值范围和归一化

像素可能以 $[0,255]$ 的整数、$[0,1]$ 的浮点或经过均值方差标准化的浮点进入模型。若每个通道的均值为 $\mu_c$、标准差为 $\sigma_c$，则：

~~~math
x'_{c,h,w}
=\frac{x_{c,h,w}-\mu_c}{\sigma_c}.
~~~

均值和标准差必须与预训练实现一致。颜色通道从 RGB 换成 BGR，或把已经归一化的输入再次归一化，都会改变视觉特征。

### 3.7.3 非正方形图片

把任意图片强行拉伸到正方形会改变物体比例；保持比例再 padding 会引入空白区域；切块可以保留细节但增加 token。应根据任务选择：

1. 分类和粗检索可以接受固定 crop。
2. 文档和图表通常需要保留版面比例。
3. OCR 需要保存原图到输入坐标的映射。
4. 定位任务要记录 crop offset 和缩放因子。

如果模型输出一个区域坐标，坐标必须明确是原图、resize 图还是某个 tile 的局部坐标。

### 3.7.4 Processor 的版本化

使用公开权重时，processor 往往包含 resize、crop、normalize、颜色和特殊尺寸策略。工程上应保存：

1. processor 名称和版本。
2. 输入尺寸与插值方式。
3. crop 或 padding 模式。
4. mean、std、颜色顺序。
5. 多图、多 crop 和拼接规则。

例如，OpenAI CLIP 的固定 revision 按短边缩放（resize）、中心裁剪、转 RGB、转张量和通道归一化的顺序构造预处理；Transformers 的 CLIPImageProcessor 文档则把 RGB 转换、缩放（resize）、裁剪（crop）、数值重缩放（rescale）、归一化（normalize）、补边（padding）与输入布局作为可配置字段。[CLIP 固定 revision 的 clip.py](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/clip.py)、[Transformers CLIPImageProcessor 文档](https://huggingface.co/docs/transformers/model_doc/clip)

更一般地，Transformers 的图像处理器可以从模型目录加载预处理配置；其文档也指出，更换 PIL 与 torchvision 后端或图像库版本可能改变缩放后的像素值。需要复现特征时，应把处理器配置、后端和相关库版本一并固定。[Transformers Image Processors 文档](https://huggingface.co/docs/transformers/image_processors) 这些是具体接口的说明，默认值和行为必须绑定到模型、processor 与库版本。

动态分辨率也有明确的模型接口。例如，Transformers 的 Qwen2-VL processor 暴露 `min_pixels`、`max_pixels`、`patch_size` 和 `merge_size` 等配置；工程师可以据此限制图像输入规模，但具体 token 数仍由处理器版本、模型配置和图片尺寸共同决定。[Qwen2-VL processor 文档](https://huggingface.co/docs/transformers/en/model_doc/qwen2_vl) 这是该模型家族的接口示例，不是所有 ViT 的通用参数。

不要在生产环境中只保存一个模型权重文件而丢掉这些配置。

## 3.8 OCR、图表和空间细节为什么困难

### 3.8.1 小文字的像素预算

若一个字符的笔画在原图中只有若干像素，resize 到模型输入后可能小于一个 patch 的局部有效区域。patch embedding 会将同一 patch 中的文字、背景和边框混合成一个向量，后续主干不一定能恢复每个字符。

这不是单纯的语言模型问题。文字在视觉输入阶段已经被缩放、裁剪或压缩，LLM 只能基于剩余表示生成结果。

### 3.8.2 图表需要多种关系

读图表至少需要：

1. 文字标签。
2. 坐标轴和刻度。
3. 图例与颜色绑定。
4. 数据点和趋势。
5. 页面中的相对位置。

全局向量可以判断“这是一张销售折线图”，却不一定能恢复某个季度的精确数值。图表问答通常需要更高分辨率、OCR、区域特征或结构化解析。

### 3.8.3 多个对象的关系

“红球在蓝盒子上方”和“蓝盒子在红球上方”包含相同对象词，却是相反关系。全局 pooling 和低分辨率 patch 可能保留对象存在，却丢掉主客体、相对位置或遮挡关系。

反事实测试可以：

1. 交换两个对象的文字描述。
2. 改变图片中对象的相对位置。
3. 保持背景和颜色不变，只改变关系。
4. 分别测试全局向量和 patch token 的变化。

如果表示对关键关系几乎不变，不能用语言输出的流畅度掩盖视觉证据不足。

### 3.8.4 可靠的补救策略

对于细粒度任务，可以组合：

~~~text
缩略图全局编码
    -> 召回相关图片或页面
局部裁剪 / OCR / 版面布局（layout）
    -> 提供精确字段和坐标
VLM 或规则验证
    -> 生成带引用的结果
~~~

以 PaddleX 3.4 的通用 OCR pipeline 为例，文本检测和文本识别是两个必需模块，方向分类与文本图像矫正则是可选模块；文档也把“漏检文本”和“文本识别不准确”列为不同故障方向。排查合同漏字段时，应先区分区域没有被检测到，还是裁出的文字区域识别错了，再决定调视觉输入、检测器还是识别器。[PaddleX 3.4 OCR 文档](https://paddlepaddle.github.io/PaddleX/3.4/en/pipeline_usage/tutorials/ocr_pipelines/OCR.html)

增加分辨率只是一个选项，不是所有问题的答案。外部 OCR 可能带来识别错误，切块可能丢跨块关系，额外模型也会增加延迟；每个补救策略都需要自己的验证集。

## 3.9 视觉特征选择与架构取舍

### 3.9.1 选择全局向量还是 patch tokens

可用下面的判断：

| 任务 | 首选表示 | 主要原因 |
| --- | --- | --- |
| 图片库主题检索 | 全局 embedding | 固定长度、索引便宜 |
| 零样本（zero-shot）粗分类 | 全局 embedding | 文本候选可直接比较 |
| 物体位置和区域引用 | patch tokens 或多尺度特征 | 保留空间网格 |
| 扫描合同字段 | OCR、局部视觉特征和 patch tokens | 需要文字与版面 |
| 多轮视觉对话 | patch tokens 加压缩策略 | 需要给语言模型提供细节 |

这张表不是绝对规则。真正系统往往采用全局召回加局部重排的组合。

### 3.9.2 CNN、全局 ViT 与层级 ViT

| 路线 | 典型优势 | 主要成本或风险 |
| --- | --- | --- |
| CNN / ResNet | 局部先验、多尺度和成熟部署 | 与语言 Transformer 接口不同 |
| 全局 ViT | 全局交互、结构统一、适合大规模预训练 | token 平方成本和数据敏感性 |
| 窗口或层级 ViT | 更高分辨率下控制 attention 成本 | 跨窗口关系和实现更复杂 |
| 混合架构 | 综合卷积与 attention 的优点 | 组件、权重和预处理契约更多 |

Swin Transformer 等层级方法通过移位窗口和分层改变全局 attention 的成本曲线；这不意味着所有高分辨率输入都变便宜，而是把交互范围、下采样和跨窗口通信重新分配。[Swin Transformer 原论文](https://arxiv.org/abs/2103.14030)

### 3.9.3 选择视觉塔的实验矩阵

对候选 vision encoder，至少比较：

1. 全局检索 Recall@K（前 K 个候选中的相关项召回率）。
2. 细粒度属性和关系准确率。
3. OCR 字符或字段准确率。
4. 输入分辨率与 token 数。
5. vision encoder 延迟和峰值显存。
6. projector 后的 VLM 任务质量。
7. 语言、领域和高风险切片。

参数量小不等于端到端更快。一个视觉塔输出四倍 token，可能让语言模型 prefill 成为主要瓶颈。

### 3.9.4 视觉特征的版本迁移

替换视觉塔时，不能只保持输出维度相同。还要核对：

1. token 数和特殊 token。
2. token 的空间顺序。
3. feature 的归一化与均值方差。
4. projector 训练是否依赖旧特征分布。
5. 位置编码和动态分辨率。
6. 训练数据与下游评估是否重新校准。

如果新旧视觉塔都输出 $[B,576,1024]$，也不代表它们的 token 语义和尺度相同。

## 3.10 Vision Encoder 与 VLM 的接口

### 3.10.1 Projector 的最小作用

下面用一组教学形状走一遍接口，不对应某个具体模型的配置：视觉塔输出 $[B,576,1024]$，语言模型需要的 hidden state 宽度是 $4096$。线性 projector 逐个处理每个视觉 token，只把最后一维从 $1024$ 映射到 $4096$；输出变成 $[B,576,4096]$，batch 数 $B$ 和 token 数 $576$ 都不变。一般地，$B$ 是一批图片的数量，$N$ 是每张图片的视觉 token 数，$d_v$ 和 $d_l$ 分别是视觉塔和语言模型的通道宽度。视觉 token 矩阵记作 $Z$：

~~~math
Z\in\mathbb{R}^{B\times N\times d_v},
~~~

线性 projector 把每个 token 的最后一维映射到语言模型需要的宽度：

~~~math
Y=ZW_p+b_p,\qquad
W_p\in\mathbb{R}^{d_v\times d_l},
\qquad
Y\in\mathbb{R}^{B\times N\times d_l}.
~~~

偏置 $b_p$ 会加到每个 token 的输出上。这个教学设定下，带偏置的线性层有 $1024\times4096+4096=4198400$ 个参数。projector 解决的是通道维度对齐。LLaVA 原论文采用可训练线性层把视觉特征映射到语言模型的词向量宽度，并把更复杂的 cross-attention 或 Q-Former 作为其他连接方案讨论；这是该模型的结构实例，不是所有 VLM 的统一配置。[LLaVA 原论文](https://arxiv.org/abs/2304.08485) 一个 MLP projector 可以增加非线性，但仍然不能替代视觉塔的空间编码，也不能把已经删除的 token 恢复出来。

### 3.10.2 视觉 token 如何进入语言序列

多模态语言模型可能把视觉 token 插入文本 token 的某个位置：

~~~text
system / user text
    -> image placeholder
    -> projected visual tokens
    -> remaining text
    -> language model
~~~

实际实现还要定义：

1. placeholder 数量与视觉 token 数的对应。
2. 多图之间的边界标记。
3. 视觉 token 的位置编码或模态标识。
4. 视觉 token 是否参与因果掩码（causal mask）的某些路径。
5. loss 是否只计算 assistant 文本。

视觉塔输出对了，不代表对话模板（chat template）和标签掩码（label mask）就对了。

### 3.10.3 冻结阶段的诊断

如果只训练 projector，出现以下现象时，根因可能在不同层：

| 现象 | 可能原因 |
| --- | --- |
| loss 不下降 | 占位符（placeholder）、数据类型（dtype）、张量形状（shape）或标签掩码（label mask）错 |
| 全局描述可用，OCR 失败 | 分辨率、patch 信息或视觉塔目标不适合 |
| 视觉问答像纯文本猜测 | visual tokens 未真正进入主干或训练监督弱 |
| 训练集好、跨域差 | 视觉塔和目标图像分布不匹配 |
| 多图顺序混乱 | token 边界、位置或样本拼接错 |

调试时应保存一批固定图片、视觉 token 统计、projector 输出范数和遮挡前后结果。

### 3.10.4 视觉信息与语言先验的分离

让语言模型回答图片问题时，至少做三种对照：

1. 原图和正确问题。
2. 关键区域遮挡但问题不变。
3. 替换成语义相反的图片但问题不变。

如果三种输入得到几乎相同的回答，说明输出可能主要来自语言先验。这个测试不能证明模型完全不使用图像，但比只看回答流畅度更接近证据检查。

## 3.11 贯穿案例：扫描合同的多级视觉编码

### 3.11.1 业务约束

企业知识库中的合同页面具有以下特点：

1. 页面尺寸和纵横比不统一。
2. 关键条款可能只有一行小字。
3. 表格、印章、页眉和脚注共同出现。
4. 用户问题同时包含主题检索和数字条件。
5. 返回结果必须带页码、区域和权限。

一个只把每页压缩成单个全局 embedding 的系统，可能能找出“合同”主题，却不能保证找对期限、金额和表格行。

### 3.11.2 两级或三级表示

可以采用：

~~~text
页面缩略图
    -> 全局 vision encoder -> 主题候选召回
候选页面
    -> 高分辨率 tile / patch tokens -> 局部视觉理解
局部区域
    -> OCR + 版面布局（layout）+ 规则核验 -> 字段和引用
~~~

沿一页教学用合同走一次这条路径。假设原图大小为 $1200\times1600$，全局视图把它等比例缩到 $336\times448$，缩放比例是 $0.28$；如果视觉塔使用 patch size $14$，网格是 $32\times24$，共 $768$ 个 patch。这个数字说明送入视觉塔的空间位置数，不说明它能读准合同小字，也不是实测延迟。

全局表示先帮助检索器找候选页。候选页中的文字区域再从原图裁出，送给高分辨率处理或 OCR。假设局部裁剪在原图中的左上角是 $(600,900)$，该 tile 以原图的 $0.56$ 倍送入识别器；识别器返回一个 tile 内坐标 $(84,56)$。在没有 padding 或旋转的教学设定下，把它还原到原图时，先除以 tile 的缩放比例，再加上裁剪起点：

~~~math
x_{\mathrm{original}}=600+\frac{84}{0.56}=750,\qquad
y_{\mathrm{original}}=900+\frac{56}{0.56}=1000.
~~~

这样，识别出的条款可以回到原始页面的位置供引用和人工复核。若中途还有 padding、旋转校正或多次裁剪，也要把这些变换按顺序记录并逆向还原；只保留最终 OCR 文本不足以形成可审计证据。

全局阶段追求候选页召回，局部阶段保留细节，OCR 和规则阶段产出可验证字段。每一级都应保存输入坐标到原图的映射。

### 3.11.3 失败案例

如果页面缩略图中的“60 天”被缩成不可见的小字，CLIP 或全局视觉塔可能只判断页面与付款有关；局部候选没有被召回，后面的 OCR 根本没有机会运行。

另一个失败是 tile 识别出“60 天”，但没有保留 tile 在原页面中的 offset，最后引用了错误区域。视觉编码准确不等于证据链完整。

### 3.11.4 评估分母

应该分别报告：

1. 页面级候选召回率。
2. 局部区域召回率。
3. OCR 字段准确率。
4. 坐标映射准确率。
5. 引用支持率。
6. 每个成功查询的视觉 token、GPU 时间和存储成本。

一个总体 VLM 分数不能替代这些层级指标，因为它无法说明错误是在缩略图、tile、OCR、坐标还是权限过滤中产生的。

## 3.12 最小可运行 Vision Encoder 成本与形状审计

下面的 demo 不依赖第三方库。它把两种网格口径明确分开，并计算：

1. padding 网格与无 padding 卷积网格。
2. patch token、CLS token 和位置表形状。
3. patch embedding 与 projector 参数量。
4. token 数和 attention score cell 的增长。
5. token 到二维坐标的映射。
6. 不同任务对分辨率的需求提示。

程序只验证算术和接口，不验证任何真实视觉模型的识别能力。图像尺寸、通道数、patch、hidden size、token 数和索引要求为整数；`cls`、`padded` 与 `bias` 是布尔开关。`detail_need` 和 0.7 判断阈值是为展示分支逻辑构造的数值，不是校准后的任务分数或推荐分辨率。

代码状态：已验证（2026-11-12；Python 3.12.9；仅 Python 标准库）

~~~python
def require_integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def padded_grid(height, width, patch):
    require_integer(height, "height", 1)
    require_integer(width, "width", 1)
    require_integer(patch, "patch", 1)
    return (height + patch - 1) // patch, (width + patch - 1) // patch


def valid_conv_grid(height, width, patch):
    require_integer(height, "height", 1)
    require_integer(width, "width", 1)
    require_integer(patch, "patch", 1)
    if height < patch or width < patch:
        raise ValueError("an unpadded patch grid needs at least one full patch")
    return (height - patch) // patch + 1, (width - patch) // patch + 1


def patch_tokens(height, width, patch, padded=True):
    grid_h, grid_w = (
        padded_grid(height, width, patch)
        if padded
        else valid_conv_grid(height, width, patch)
    )
    return grid_h * grid_w


def patch_vector_dim(channels, patch):
    require_integer(channels, "channels", 1)
    require_integer(patch, "patch", 1)
    return channels * patch * patch


def patch_embedding_params(channels, patch, hidden, bias=True):
    require_integer(hidden, "hidden", 1)
    if not isinstance(bias, bool):
        raise ValueError("bias must be a boolean")
    params = patch_vector_dim(channels, patch) * hidden
    return params + (hidden if bias else 0)


def position_shape(height, width, patch, hidden, cls=True, padded=True):
    require_integer(hidden, "hidden", 1)
    if not isinstance(cls, bool) or not isinstance(padded, bool):
        raise ValueError("cls and padded must be booleans")
    tokens = patch_tokens(height, width, patch, padded=padded)
    return (tokens + (1 if cls else 0), hidden)


def attention_cells(tokens):
    require_integer(tokens, "tokens", 1)
    return tokens * tokens


def projector_params(vision_hidden, llm_hidden, bias=True):
    require_integer(vision_hidden, "vision_hidden", 1)
    require_integer(llm_hidden, "llm_hidden", 1)
    if not isinstance(bias, bool):
        raise ValueError("bias must be a boolean")
    params = vision_hidden * llm_hidden
    return params + (llm_hidden if bias else 0)


def token_coordinate(index, grid_width, patch, cls=True, grid_height=None):
    require_integer(index, "index", 0)
    require_integer(grid_width, "grid_width", 1)
    require_integer(patch, "patch", 1)
    if not isinstance(cls, bool):
        raise ValueError("cls must be a boolean")
    patch_index = index - 1 if cls else index
    if patch_index < 0:
        raise ValueError("CLS token has no patch coordinate")
    if grid_height is not None:
        require_integer(grid_height, "grid_height", 1)
    if grid_height is not None and patch_index >= grid_height * grid_width:
        raise ValueError("patch index is outside the grid")
    row, column = divmod(patch_index, grid_width)
    return {
        "row": row,
        "column": column,
        "center_y": (row + 0.5) * patch,
        "center_x": (column + 0.5) * patch,
    }


resolutions = [
    {"name": "224_square", "height": 224, "width": 224},
    {"name": "336_square", "height": 336, "width": 336},
    {"name": "448_square", "height": 448, "width": 448},
    {"name": "672_by_448", "height": 672, "width": 448},
]
patch = 14
channels = 3
vision_hidden = 1024
llm_hidden = 4096

resolution_table = []
for item in resolutions:
    grid = padded_grid(item["height"], item["width"], patch)
    tokens = patch_tokens(item["height"], item["width"], patch, padded=True)
    sequence_length = tokens + 1
    resolution_table.append(
        {
            "name": item["name"],
            "grid": grid,
            "patch_tokens": tokens,
            "with_cls": sequence_length,
            "attn_cells": attention_cells(sequence_length),
        }
    )

base_cells = resolution_table[0]["attn_cells"]
for row in resolution_table:
    row["attn_vs_224"] = round(row["attn_cells"] / base_cells, 2)

shape_audit = {
    "padded_225_patch14": padded_grid(225, 225, 14),
    "valid_225_patch14": valid_conv_grid(225, 225, 14),
    "padded_336_patch14": padded_grid(336, 336, 14),
    "patch_vector_dim": patch_vector_dim(channels, patch),
    "patch_weight": (vision_hidden, channels, patch, patch),
    "position_embedding": position_shape(
        336,
        336,
        patch,
        vision_hidden,
        cls=True,
        padded=True,
    ),
    "projected_tokens": (
        2,
        patch_tokens(336, 336, patch, padded=True),
        llm_hidden,
    ),
    "token_25_coordinate": token_coordinate(
        index=25,
        grid_width=24,
        grid_height=24,
        patch=patch,
        cls=True,
    ),
}

parameter_audit = {
    "patch_embedding_with_bias": patch_embedding_params(
        channels,
        patch,
        vision_hidden,
        bias=True,
    ),
    "projector_with_bias": projector_params(
        vision_hidden,
        llm_hidden,
        bias=True,
    ),
}

task_tradeoffs = [
    {
        "name": "image_caption",
        "detail_need": 0.35,
        "tokens": patch_tokens(224, 224, patch, padded=True),
    },
    {
        "name": "chart_qa",
        "detail_need": 0.75,
        "tokens": patch_tokens(336, 336, patch, padded=True),
    },
    {
        "name": "dense_ocr",
        "detail_need": 0.92,
        "tokens": patch_tokens(448, 448, patch, padded=True),
    },
]
for item in task_tradeoffs:
    item["needs_high_resolution"] = item["detail_need"] >= 0.7
    item["over_1k_tokens"] = item["tokens"] > 1000

checks = {
    "padding_and_valid_are_distinct": (
        shape_audit["padded_225_patch14"] == (17, 17)
        and shape_audit["valid_225_patch14"] == (16, 16)
    ),
    "padded_336_grid_ok": (
        shape_audit["padded_336_patch14"] == (24, 24)
    ),
    "position_shape_ok": (
        shape_audit["position_embedding"] == (577, 1024)
    ),
    "projector_shape_ok": (
        shape_audit["projected_tokens"] == (2, 576, 4096)
    ),
    "attention_cost_grows": (
        resolution_table[2]["attn_vs_224"]
        > resolution_table[1]["attn_vs_224"]
        > 1.0
    ),
    "coordinate_mapping_ok": (
        shape_audit["token_25_coordinate"]["row"] == 1
        and shape_audit["token_25_coordinate"]["column"] == 0
    ),
    "ocr_cost_is_visible": (
        task_tradeoffs[2]["needs_high_resolution"]
        and task_tradeoffs[2]["over_1k_tokens"]
    ),
}

signals = []
actions = []
if not checks["padding_and_valid_are_distinct"]:
    signals.append("padding and valid-convolution grids disagree with the contract")
    actions.append("inspect resize, padding and patch convolution settings")
if not checks["position_shape_ok"]:
    signals.append("position embedding length does not match the visual sequence")
    actions.append("inspect grid dimensions, CLS token and interpolation")
if not checks["coordinate_mapping_ok"]:
    signals.append("patch index does not map to the expected grid coordinate")
    actions.append("inspect token order and special-token offset")
if not checks["ocr_cost_is_visible"]:
    signals.append("the high-resolution OCR scenario was not identified")
    actions.append("inspect task requirements and token budget")

decision = (
    "continue_to_encoder_benchmark"
    if all(checks.values())
    else "repair_visual_shape_contract"
)

print("resolution_table=", resolution_table)
print("shape_audit=", shape_audit)
print("parameter_audit=", parameter_audit)
print("task_tradeoffs=", task_tradeoffs)
print("signals=", signals)
print("actions=", actions)
print("checks=", checks)
print("decision=", decision)
~~~

按代码中的补齐网格口径，输入边长为 $224$、$336$、$448$ 时，patch token 分别是 $256$、$576$、$1024$；边长 $336$ 的 CLS 加 patch 序列长度是 $577$，projector 输出形状是 $(2,576,4096)$。对 $225\times225$ 图片使用 patch size $14$ 时，补齐网格有 $289$ 个 token，无 padding 卷积有 $256$ 个 token，程序把两种口径同时打印出来，避免把 ceil 和 floor 混为一谈。RGB、patch size $14$、hidden size $1024$ 的 patch embedding 含 bias 时有 $603136$ 个参数；$1024\to4096$ 的 projector 含 bias 时有 $4198400$ 个参数。索引 $25$ 在计入 CLS 偏移后对应第 $1$ 行、第 $0$ 列，patch 中心是 $(x,y)=(7,21)$ 像素。输入边长 $224$ 与 $448$ 时，单样本、单 head attention score cell 分别为 $66049$ 和 $1050625$，比例约为 $15.91$。

这个实验没有运行 Transformer，也没有读取真实图片。它只证明形状、参数量、位置索引和成本估算彼此一致。真实视觉编码器还需要在目标分辨率、目标硬件和任务切片上评估。

## 3.13 练习：把视觉表示和任务联系起来

1. 对 $225\times225$、patch size 为 $14$ 的图片，分别计算无 padding 和补齐网格的 token 数。
2. 推导 Conv2d 的输出尺寸公式，并说明 stride、padding 和 dilation 的作用。
3. 设 patch 网格为 $24\times24$ 且有 CLS token，计算第 $25$ 个序号对应的行列坐标。
4. 比较 CLS、平均池化和 patch tokens 在图像检索、OCR、定位中的责任。
5. 说明输入边长从 $224$ 增至 $448$ 时，token 数和全局 attention score cell 如何变化。
6. 为扫描合同设计缩略图、tile 和 OCR 三阶段的坐标映射。
7. 选择一个 CNN 和一个 ViT，列出它们的输入预处理、输出层、空间步幅和参数版本。
8. 解释为什么位置 embedding 从 224 插值到 336 后，不能直接宣称 OCR 能力提升。
9. 设计遮挡、换背景和交换对象位置三个反事实实验，比较全局向量和 patch token 的变化。
10. 计算视觉 token 为 576、文本 token 为 2048、回答预算为 1024 时的上下文占用，并讨论多图场景。
11. 设计冻结视觉塔、只训练 projector 的最小实验，列出应记录的 shape、范数和 loss。
12. 为 CLIP 召回加局部 OCR 重排的合同检索系统写出页面召回率、字段准确率和引用支持率的分母。

## 3.14 资料入口与证据边界

1. He et al., Deep Residual Learning for Image Recognition，ResNet 原始论文：<https://arxiv.org/abs/1512.03385>。
2. Dosovitskiy et al., An Image is Worth 16x16 Words，ViT 原始论文：<https://arxiv.org/abs/2010.11929>。
3. Radford et al., Learning Transferable Visual Models From Natural Language，CLIP 原始论文：<https://arxiv.org/abs/2103.00020>。
4. Zhai et al., Sigmoid Loss for Language Image Pre-Training，SigLIP 原始论文：<https://arxiv.org/abs/2303.15343>。
5. He et al., Masked Autoencoders Are Scalable Vision Learners，MAE 原始论文：<https://arxiv.org/abs/2111.06377>。
6. Liu et al., Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows：<https://arxiv.org/abs/2103.14030>。
7. Siméoni et al., DINOv3，arXiv v1（自监督 dense features、Gram anchoring、分辨率适配与文本对齐）：<https://arxiv.org/abs/2508.10104v1>。
8. Qwen Team, Qwen3-VL Technical Report，arXiv v2（DeepStack 多层 ViT 特征）：<https://arxiv.org/abs/2511.21631v2>。
9. OpenAI CLIP 官方源码，固定 revision：[model.py](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py) 与 [clip.py](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/clip.py)。
10. Hugging Face Transformers, [CLIPImageProcessor 文档](https://huggingface.co/docs/transformers/model_doc/clip)，访问日期 2026-11-11；动态文档，具体参数随库版本核对。
11. PyTorch 2.15，[Conv2d 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html) 与 [scaled dot product attention 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)，访问日期 2026-12-02。
12. Hugging Face Transformers，[Image Processors 文档](https://huggingface.co/docs/transformers/image_processors)，访问日期 2026-12-02；动态文档，后端和图像库版本会影响预处理行为。
13. PaddleX 3.4，[General OCR Pipeline 文档](https://paddlepaddle.github.io/PaddleX/3.4/en/pipeline_usage/tutorials/ocr_pipelines/OCR.html)，访问日期 2026-12-02；用于核对该版本的检测、识别及文档预处理模块边界。
14. Liu et al., Visual Instruction Tuning（LLaVA），原论文：<https://arxiv.org/abs/2304.08485>；支持该论文采用线性投影层连接视觉特征与语言模型词向量空间的具体架构说明。
15. Hugging Face Transformers，[Qwen2-VL 文档](https://huggingface.co/docs/transformers/en/model_doc/qwen2_vl)，访问日期 2026-12-02；动态文档，核对 Qwen2-VL processor 的 `min_pixels`、`max_pixels`、`patch_size` 和 `merge_size` 配置入口。

这些资料分别支持残差 CNN、patch Transformer、图文对齐、sigmoid 配对目标、掩码视觉预训练、层级窗口 attention、自监督密集视觉特征、某个 VLM 的多层特征设计及指定 revision 的公开 CLIP 实现。它们不能直接证明任意视觉塔的 OCR、文档理解、VLM 对话质量、吞吐、价格或安全率。模型卡和 processor 文档中的分辨率、pooling、特殊 token 与实际权重版本必须绑定记录。

当一个视觉塔被描述为“高分辨率”“支持动态尺寸”或“适合 OCR”时，应继续核对：

1. 高分辨率是 resize、padding、tiling 还是多尺度输入。
2. token 数和位置编码如何变化。
3. 返回的是全局向量、patch tokens 还是多层特征。
4. OCR 评估是字符、字段、区域还是端到端回答。
5. 小字、表格、旋转文本和低资源语言是否有单独切片。
6. 结果是否使用了外部 OCR 或规则后处理。
7. 成本是否包含视觉塔、LLM prefill、缓存和索引。

## 3.15 本章回顾

Vision encoder 把像素转换为全局向量、patch tokens 或多层视觉特征。CNN 用局部卷积、权重共享和层级下采样建立视觉归纳偏置；ViT 用 patch embedding 把图像变成序列，再用位置表示和 Transformer 建模跨区域关系。

输入尺寸、patch size、padding 和 token 顺序共同决定视觉 shape。补齐网格使用 ceil，无 padding 的 stride patch 卷积使用 floor；两种口径必须分开。CLS 或 pooling 适合固定长度的全局任务，patch tokens 和多层特征更适合空间、OCR、图表和细粒度任务。

分辨率提高会增加 token 数，固定 patch 下大致按面积增长，全局 attention 的 score cell 还会出现平方项。动态 resize、切块、token merging、token pruning 和 OCR 都是在信息与成本之间重新分配预算，不能只根据 token 数宣称能力或安全性。

CLIP、SigLIP、MAE 等预训练目标会塑造不同的视觉表示；projector 只能对齐通道维，不能恢复视觉塔已经丢失的信息。可靠的 VLM 视觉入口必须同时满足预处理、位置、token、projector、上下文、证据和评估契约。

下一章将讨论 VLM 架构，进一步解释视觉 token 如何进入语言模型、connector 如何训练，以及多轮图文对话中哪些内容属于输入证据、哪些内容才是生成目标。

## 本章面试题

**Q1：像素怎样变成视觉表示？CNN 与 ViT 的基本路径和 shape 有什么不同？**
回答要点：输入图像 [B,C,H,W]（或 [B,H,W,C]）；CNN 用卷积核/stride/padding/池化/归一化/激活逐层提取局部特征，输出 [B,C_out,H',W'] 或全局池化向量；ViT 把图像切成 P×P patch，展平线性投影成 [B,N,D]（N=H/P×W/P，常加 cls token/位置编码），经 Transformer 层 self-attention/MLP，输出 patch token/全局表示。两者最终可接分类头/投影/connector；shape/分辨率/通道/位置/归一化/预处理必须匹配。视觉编码器不仅输出一个向量，也可保留 patch/多层特征用于 OCR/grounding/检测。

**Q2：CNN 的局部归纳偏置和层级特征有什么优势/限制？**
回答要点：卷积局部连接/权值共享/平移近似等变带来样本效率/局部边缘/纹理/层级感受野，适合图像局部模式、检测/分割/中小数据；但全局关系/长程依赖/任意空间对应需要堆层/注意力/池化，感受野/下采样可能丢小字/位置；固定卷积核/尺度对旋转/分辨率/域变化敏感。CNN 特征层级/多尺度可用于文档/医学/视频，仍要预训练/数据增强/域适配；不能仅凭“CNN 比 ViT 数据少”判断目标任务优劣，需比较数据规模/分辨率/延迟/精度/域外。

**Q3：ViT 的 patch token、CLS token、位置编码和注意力复杂度是什么？**
回答要点：图像切 patch/展平/线性投影得到 N=HW/P² token，加位置编码（可学习/2D/RoPE 等），可加 CLS/全局 pooling，经多头 self-attention；每层全局 attention 计算/显存约 O(N²D)（实际按头和实现），高分辨率/patch 小→N 大→二次增长。ViT 缺少卷积局部偏置/需要大规模预训练/数据增强/正则/分辨率适配；patch 大小/重叠/动态分辨率/多尺度影响细节/OCR/小物体/成本。CLS token 不是唯一可用表示，patch tokens/中间层/attention 可做密集/grounding；位置编码/分辨率改变需验证迁移。

**Q4：全局向量、patch tokens 和多层特征分别适合什么任务？怎样选择视觉特征？**
回答要点：全局向量（CLS/池化/投影）适合图像级分类/检索/对齐，压缩强但丢空间/细节/多物体/小字；patch tokens 保留局部/空间位置，适合 VQA/grounding/OCR/检测/分割但 token 多/上下文/attention 成本高；多层特征兼顾低层纹理/边缘/小字与高层语义，适合 OCR/文档/细粒度/分割，但融合/选层/维度/对齐复杂。选择按任务/分辨率/目标对象/证据/延迟/显存/训练预算；不能只用全局向量做 OCR/计数/空间，也不能把所有 patch 无压缩塞进 LLM；需评测证据/定位/任务成功/成本并做反事实/遮挡/裁剪验证。

**Q5：分辨率、patch 大小和视觉 token 预算怎样互相影响？**
回答要点：patch token 数约 (H/P)×(W/P)（加 cls/特殊 token/动态裁剪）；分辨率翻倍/ patch 减半使 token 数约 4 倍，attention/KV/上下文/延迟/显存显著增加；高分辨率帮助小字/OCR/细粒度/空间，但可能超过上下文/预算、增加 prefill/注意力二次成本。OCR/文档/截图/小物体常需高分辨率/裁剪/多尺度/切块，分类/场景理解可更低分辨率；动态分辨率/adaptive patch/区域裁剪/两阶段检索可按需分配。预算要区分 patch 编码器计算、connector 压缩/固定 query、LLM 上下文、KV 缓存与延迟，并测量质量-成本曲线与超预算回退。

**Q6：视觉编码器的预训练目标和数据怎样影响下游能力/域适配？**
回答要点：监督 ImageNet 分类、图文对比（CLIP/SigLIP）、掩码重建（MAE）/自蒸馏（DINO）/生成/多任务等目标学到的特征不同：分类/对比偏全局语义/语言对齐，MAE/自监督偏局部/结构，OCR/文档需高分辨率/文本/布局数据。数据规模/域/语言/分辨率/标注/噪声/版权/隐私影响偏差/鲁棒性；冻结 encoder 可省训练但域偏移（医学/工业/票据/低清）可能无法修正，解冻/继续预训练/适配器/LoRA/领域数据需验证遗忘/成本。评估要分目标任务/域/分辨率/小字/长尾/安全，不用单一 ImageNet/零样本分数。

**Q7：视觉预处理为什么是输入契约？常见错误有哪些？**
回答要点：预处理包括解码/色彩空间/方向（EXIF）/resize/裁剪/缩放/插值/归一化均值方差/patch/通道顺序/数据类型/压缩/旋转/填充/OCR 前处理；必须与训练/模型/processor 版本/分辨率/patch 一致。错误：训练与推理 resize/归一化不一致、长宽比拉伸/裁剪丢关键区域、忽略 EXIF 旋转、颜色空间/通道错、低分辨率/过度压缩小字、JPEG/PNG/透明通道、DICOM/医疗窗宽窗位、视频帧采样/时间戳丢掉；会导致输入分布偏移/证据丢失。保存原图 hash/预处理参数/版本/裁剪坐标/旋转/置信，评估用原始/变换/反事实与目标域验证。

**Q8：OCR、图表、空间细节为什么对视觉编码器困难？合同扫描案例怎样审计？**
回答要点：OCR/小字需要高分辨率/局部细节/位置/多尺度，patch/下采样/全局池化会把字符/笔画/表格行列/数字/单位压丢；图表需要轴/图例/数值/关系/布局；空间需要坐标/物体/关系/遮挡/视角，全局向量不足以表达。合同扫描审计要固定扫描 DPI/旋转/裁剪/压缩/OCR/视觉 encoder/分辨率/patch/OCR 与视觉融合/模型/版本，评估字段/金额/日期/条款/表格/引用区域/拒答/权限/延迟/成本，分层按版式/清晰度/语言/扫描源/旧版本，做裁剪/旋转/遮挡/改数字/高分辨率/OCR 对照；离线/在线监控证据/错误，明确视觉 encoder 与 OCR/LLM 的责任边界。
