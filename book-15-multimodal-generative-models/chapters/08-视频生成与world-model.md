# 第 8 章：视频生成与 World Model——从像素序列到可交互的动态模型

先看一个贯穿本章的小场景：桌上有个杯子，机器人手臂把它推向桌边。我们会用同一个场景回答三种不同问题：模型能不能生成一段“机器人推杯子”的视频？看过前几帧和一个指定动作后，能不能预测杯子接下来会怎样？规划器能不能比较不同动作，选一个能把杯子推到目标位置的动作，并在真实观察后继续修正？

这三问对应的系统能力逐步变强。第一问主要检查画面和时间是否符合条件；第二问检查历史、动作和未来之间的关系；第三问还要求预测能用于行动，并接受闭环验证。把三问混成一句“模型理解了物理”，会让演示视频看起来像证据，却回答不了模型在真实项目中的职责和边界。

视频也不只是多张图片排在一起。逐帧生成后拼接，可能每一帧都清楚，杯子却忽左忽右，机器人手臂中途变形，或杯子穿过桌面。模型需要同时处理空间外观、时间变化、条件约束和失败后的检查。

读完本章，应该能在项目讨论或面试中做到四件事：

1. 用帧率、时长、分辨率、patch 和 latent 压缩估算工作量，并说明这些数不是实际延迟。
2. 用输入、处理过程和失败边界比较 video diffusion、离散视频 token、自回归模型和时空 Transformer。
3. 把闪烁、身份漂移、动作、遮挡和物理后果分别变成可检查的测试。
4. 依据是否接收动作、是否做 rollout、是否进入规划闭环，判断系统是视频生成器、视频预测器还是控制型 world model。

## 8.0 研究对象、资料层级与证据边界

### 8.0.1 三个容易混淆的对象

先用“机器人推杯子”把三种能力分开：

| 项目给模型什么 | 模型要交付什么 | 能据此声称什么 | 还不能据此声称什么 |
| --- | --- | --- | --- |
| 文本“机器人把杯子推向桌边” | 一段符合描述的视频 | 它能按文本生成视频样片 | 它知道真实杯子会不会掉下桌，或动作能否执行 |
| 机器人和杯子的历史帧；可选一条动作 | 后续帧或未来状态预测 | 它能在指定历史和动作下预测未来 | 它能处理不同动作，或预测误差能支撑长期规划 |
| 当前状态、候选动作、目标与环境反馈 | 预测候选动作后果，选动作、执行并重新观察 | 它参与了一个动作条件的规划闭环 | 少量闭环成功就能证明开放环境安全或通用 |

视频生成器主要回答“画面怎么续”；视频预测器回答“给定这段历史，后面可能发生什么”；控制型 world model 还要回答“选哪个动作更可能达成目标”。输出像素不是必要条件，关键是内部状态和预测是否保留了决策需要的信息。

面试时可以顺着表格追问：系统收到什么条件？输出怎样验证？验证结果能支持哪一级能力声明？这样能避免仅凭产品名称、演示视频或论文标题把生成能力说成规划能力。

### 8.0.2 资料为什么要分层

以“机器人推杯子”为例，论文可以说明一种模型怎样训练或评测，官方产品页可能只展示支持的输入和输出，模型卡能锁定某个 checkpoint 的接口；三者都不能替代目标机器人的闭环测试。视频生成的公开材料经常同时包含论文、产品页面、演示视频、模型卡和媒体报道。它们支持的结论不一样。本章采用下面的证据层级：

| 资料类型 | 可以支持的结论 | 不能直接支持的结论 |
| --- | --- | --- |
| 原始论文 | 论文作者公开的表示、训练目标、实验设置和结果 | 论文之外版本的全部行为 |
| 官方技术说明 | 产品公开的能力范围、示例和安全说明 | 未公开的参数量、数据配方和内部模块 |
| 官方代码或模型卡 | 某个版本的接口、权重和推理配置 | 所有平台部署后的质量和延迟 |
| 评估论文与 benchmark | 指标定义、测试维度和公开实验 | 指标等价于人类整体体验 |
| 教学 demo | 形状、算术和简化模型的可复核结论 | 真实视频的物理真实性和产品可靠性 |
| 新闻或二次解读 | 线索和时间背景 | 关键架构事实和性能保证 |

技术论文可用于比较公开方法和作者报告的实验，例如 [Video Diffusion Models](https://arxiv.org/abs/2204.03458)、[Lumiere](https://arxiv.org/abs/2401.12945)、[CogVideoX](https://arxiv.org/abs/2408.06072) 与 [DreamerV3](https://arxiv.org/abs/2301.04104)；FVD、VBench 等评测论文说明各自的指标和任务协议。OpenAI 的 [2024 年 Sora 研究说明](https://openai.com/index/video-generation-models-as-world-simulators/)只公开时空 patch 表示及定性能力展示，并明确没有给出完整模型和实现细节，因此不能据此补写内部训练配方或生产性能。

### 8.0.3 初学者地图与专家地图

先沿杯子这条路径走一遍：数据管道把连续视频整理成帧和时间戳，编码器把它压成 latent 或 token，生成/预测模块读取文本、参考帧或动作，解码器输出视频，最后用逐帧和任务测试检查杯子是否按要求移动。初学者可以先记住这条数据流：

~~~text
文本、图片、历史视频或动作
    -> 条件表示
    -> 视频 latent 或视频 token
    -> 时空生成 / 预测模型
    -> 解码器或视频渲染器
    -> 视频与质量、安全检查
~~~

要接手工程问题时，再逐段查清这条数据流的契约：

- 帧率和时间戳是否均匀；
- 输入视频使用 [B,C,T,H,W] 还是 [B,T,H,W,C]；
- 空间和时间压缩是否使用向上取整、padding 或 causal 编码；
- denoiser 预测的是 epsilon、x_0 还是 velocity；
- 条件是拼接到 token 序列、进入 cross-attention，还是通过 adapter 注入；
- 长视频是否一次性生成，还是分块、滑窗或层级生成；
- 评估究竟测单帧质量、时间一致性、动作后果，还是闭环任务成功率。

## 8.1 视频不是图片列表：时间维度改变了任务

### 8.1.1 从静态信号到动态信号

先算一段桌面视频有多大：5 秒、24 fps 约有 120 帧；每帧 1280×720、RGB 三通道，因此原始数据包含约 3.32 亿个数值，还没有计算模型的中间激活和反复去噪。这就是视频不能简单按“几张图片”估预算的原因。

单张 RGB 图片是二维空间信号；视频则把这些帧按时间顺序放在一起，可以表示为：

~~~math
X=\{x_1,x_2,\ldots,x_T\},\qquad x_t\in\mathbb{R}^{C\times H\times W}
~~~

其中 T 是帧数，C 是通道数，H 和 W 是帧的高和宽。若帧率为 r 帧每秒、持续时间为 D 秒，先用下面的关系估计帧数：

~~~math
T\approx rD.
~~~

回到上面的例子，120 帧、每帧 1280×720、3 个通道，原始 RGB 元素量约为：

~~~math
3\times120\times720\times1280=331{,}776{,}000.
~~~

这个数还没有计算中间激活、模型参数、梯度和多次采样。视频的困难首先是数据量的困难，然后才是语义和物理推理的困难。

### 8.1.2 单帧质量为什么不够

假设项目要求“机器人外观不变、杯子向右移动、停在桌边以内、全程不能穿过桌面”。先把它拆成几项验收：画面清楚记为 $E_s$，文本和对象条件正确记为 $E_c$，应稳定的身份与背景记为 $E_t$，动作完成记为 $E_m$，物理后果合理记为 $E_p$。画面再清楚，只要杯子穿透桌面，验收仍然失败；成功更像是所有必需条件都通过：

~~~math
E_{\mathrm{success}}=
E_s\cap E_c\cap E_t\cap E_m\cap E_p.
~~~

用交集表达的是这组任务验收条件，不是所有项目通用的单一质量公式。例如：

- 每帧都清晰，但人物身份每两秒变化一次；
- 动作很流畅，但文字牌匾在每帧变形；
- 镜头很稳定，但球体穿过桌面；
- 文本对象都出现了，但“先拿杯子再放到桌上”的顺序反了。

图像评估通常可以在一张图片上完成，而视频评估必须观察相邻帧、较长时间窗口，有时还需要对动作和因果后果提出问题。

### 8.1.3 时间一致性并不等于静止

一个容易犯的误解是：只要所有帧几乎一样，视频就很稳定。实际上，完全不动的画面可能具有很低的闪烁，却没有完成“奔跑”“倒水”或“镜头推进”等动作条件。

所以时间质量至少包含两个方向：

1. 保持不应改变的属性，例如身份、背景结构和文字内容。
2. 允许并准确表现应当改变的属性，例如位置、姿态、镜头和光照。

真正的时序评估要同时检查“该稳定的是否稳定”和“该变化的是否变化”。

## 8.2 视频数据表示：帧、时间戳与张量布局

### 8.2.1 帧率和时间戳

桌面摄像头每秒采 24 帧，机器人控制器每秒记录 10 次动作。第 10 帧和第 10 条控制记录并不对应同一时刻；要正确配对，先看帧的真实时间戳以及它和上一帧相差多久：

~~~math
\Delta\tau_t=\tau_t-\tau_{t-1}.
~~~

固定帧率假设要求这些间隔近似相同。手机拍摄、网络传输和多传感器采集可能产生可变帧率；若模型只看帧序号，就可能把“快速动作被稀疏采到”误认为“慢动作被密集采到”。

工程系统应在数据管道中明确：

- 是否重采样到固定 fps；
- 丢帧和重复帧如何处理；
- 音频与视频是否按统一时钟对齐；
- 训练时的时间裁剪是否保留动作起点和终点。

### 8.2.2 常见张量布局

原始文件中的帧序列常被描述为：

~~~text
video: [T, H, W, C]
~~~

深度学习代码中也常见下面的布局：

~~~text
[B, C, T, H, W]
[B, T, C, H, W]
[B, T, H, W, C]
~~~

B 是 batch size，C 是通道数，T 是帧数，H,W 是空间分辨率。布局本身没有谁绝对正确，但模型的卷积、注意力、位置编码和数据增强必须使用同一个约定。把 [B,T,H,W,C] 直接传给期望 [B,C,T,H,W] 的 3D 卷积，可能不会立刻报错，却会把时间维当成通道维，造成非常难排查的训练失败。

最小的工程契约应包括：shape、dtype、数值范围、时间顺序、fps、padding mask 和有效帧 mask。对于变长视频，T 只是批次中的最大长度，不能把 padding 帧当成真实观测参与 loss。

### 8.2.3 视频裁剪是数据分布的一部分

假设杯子在第 20 帧开始移动、第 38 帧停下。只截取中间 12 帧，模型会看见杯子在动，却看不到动作从哪开始、最后停在哪里。若原视频有 T 帧、窗口长度为 L，合法起点范围是：

~~~math
0\leq k\leq T-L.
~~~

若动作发生在 [a,b]，随机窗口可能完全不包含它，也可能只包含动作中间的一小段。模型因此学到的不是“动作如何发生”，而可能只是背景和局部姿态。

对动作、因果和交互任务，采样策略应记录：窗口覆盖率、动作起点是否可见、前置状态是否保留、末态是否保留，以及相邻窗口是否重叠。数据增强可以改变颜色、裁剪和噪声，但不能无意中破坏时间顺序。

## 8.3 时空 patch 与 token 预算

### 8.3.1 逐帧空间 patch

用桌上机器人视频做一次数数：单帧为 256×256，patch 为 16×16，所以一帧铺成 16×16 个小块；16 帧合起来有 4096 个空间 token。每帧独立切块能保留各自的空间细节，但尚未把跨帧运动放进同一个 token。一般地，若 H、W 能被 P 整除，每帧 token 数为：

~~~math
N_{\mathrm{frame}}^{(1)}=\frac{H}{P}\frac{W}{P}.
~~~

如果高度或宽度不能整除 patch 大小，实现通常会补齐边缘；这时要按实际取整方式计算，而不能直接截掉余数：

~~~math
N_{\mathrm{frame}}=T\left\lceil\frac{H}{P}\right\rceil\left\lceil\frac{W}{P}\right\rceil.
~~~

这里的 N_frame 是整个视频的 token 数。它保留了每一帧的空间细节，但没有在 token 内部显式聚合短时间运动。

### 8.3.2 时空 patch

如果每个 token 一次覆盖连续 2 帧和一个 16×16 区域，它就能把一小段局部时间信息和空间信息放在一起。这个 token 的输入小块可写成：

~~~math
\mathcal{P}_{i,j,k}\in\mathbb{R}^{C\times P_t\times P\times P}.
~~~

对 16 帧、256×256、空间 patch 16、时间 patch 2 的视频，时间方向从 16 组变成 8 组，空间方向仍是 16×16，所以 token 总数为 2048。一般计数关系为：

~~~math
N_{\mathrm{st}}=\left\lceil\frac{T}{P_t}\right\rceil\left\lceil\frac{H}{P}\right\rceil\left\lceil\frac{W}{P}\right\rceil.
~~~

如果 P_t=2，时间方向 token 数大约减半；代价是一个 token 混合了两帧的信息。快速运动、小物体和短暂遮挡可能在这个聚合过程中被平均掉。

### 8.3.3 一次手算

考虑 16 帧、256 x 256 的视频，空间 patch 为 16 x 16：

~~~math
N_{\mathrm{frame}}=16\times16\times16=4096.
~~~

如果时间 patch 为 2：

~~~math
N_{\mathrm{st}}=8\times16\times16=2048.
~~~

这只是 token 数减半，并不代表总计算量一定减半。每个时空 patch 的输入元素也增加了，投影层的通道维、时空位置编码、层数和注意力实现都会影响真实成本。

### 8.3.4 Attention 的平方成本

刚才的切分把 token 从 4096 降到 2048。若对所有 token 做 full self-attention，需要比较每个 token 和其他 token；只看注意力矩阵，4096 个 token 对应约 4096² 个位置，2048 个 token 对应约 2048² 个位置。一般规模随 token 数平方变化：

~~~math
C_{\mathrm{attn}}\propto N^2.
~~~

在这个简化计算里，矩阵位置数降为原来的四分之一：

~~~math
\frac{2048^2}{4096^2}=\frac14.
~~~

这解释了时空压缩的价值，也解释了为什么过度压缩会损失小目标和快速动作。工程上常用局部注意力、分块注意力、时间/空间分解注意力、稀疏注意力或 latent 压缩，把平方项限制在可承受范围内。

### 8.3.5 token 预算不是能力预算

更少 token 只能说明计算账本更便宜，不能说明语义能力更强。一个 token 预算评估至少要同时记录：

- 视觉 token 数；
- 文本 token 数；
- 条件控制 token 数；
- denoising step 或自回归长度；
- batch size 和并行度；
- 中间激活峰值；
- 解码和后处理成本。

如果只比较 token 数，却没有固定视频时长、分辨率、fps 和采样步数，比较结果很容易失真。

## 8.4 视频 latent：为什么不直接在像素上生成

### 8.4.1 像素空间的成本

16 帧、256×256、RGB 的桌面视频含有 3,145,728 个输入数值，模型还要在去噪步骤中反复处理它们。把完整批次张量记下来，形状为：

~~~math
X\in\mathbb{R}^{B\times3\times T\times H\times W}.
~~~

如果每一步都在这个像素空间去噪，卷积或注意力都要处理很大的时空张量。即使激活用半精度保存，长视频也会迅速压到显存和带宽预算。

因此许多系统先使用视频 VAE 或其他编码器，把视频压缩成 latent：

~~~math
Z=E_\phi(X),\qquad \hat{X}=D_\psi(Z).
~~~

生成模型在 Z 中加噪和去噪，最后通过 D_psi 解码回视频。

### 8.4.2 时空压缩比

用刚才的 16 帧桌面视频估算压缩收益：若时间缩小 4 倍、宽高各缩小 8 倍，4 个 latent 通道的形状是 4×4×32×32，共 16,384 个数值；原始 RGB 有 3,145,728 个，latent 的元素数约为原来的 1/192。可以把 latent 理解为模型内部更小的工作表示，模型在它上面生成，最后再解码回视频。这个比例只数张量元素。对一般的时间压缩 $f_t$、空间压缩 $f_s$ 和 latent 通道 $C_z$，忽略 padding 与取整时，形状为：

~~~math
Z\in\mathbb{R}^{B\times C_z\times T/f_t\times H/f_s\times W/f_s}.
~~~

因此 latent 元素数相对 RGB 元素数的粗略比例为：

~~~math
R_{\mathrm{latent}}=
\frac{C_z(T/f_t)(H/f_s)(W/f_s)}{3THW}
=\frac{C_z}{3f_tf_s^2}.
~~~

例如 C_z=4、f_t=4、f_s=8 时：

~~~math
R_{\mathrm{latent}}=\frac{4}{3\times4\times8^2}=\frac1{192}\approx0.005208.
~~~

这只是元素数量的理想化比例，不是显存比例，也不是质量比例。模型还需要 feature map、注意力缓存、解码器激活和临时 buffer。

### 8.4.3 压缩的收益与代价

latent 压缩的收益包括：

1. 减少每一步 denoising 的时空元素数量。
2. 让更大的时间窗口可以放入训练和推理预算。
3. 可以复用图像生成模型中的空间表征和文本条件接口。

代价包括：

1. VAE 重建会丢失细小文字、细线和高频纹理。
2. 时间压缩可能抹掉短暂动作和瞬间接触。
3. 编码器的错误会成为生成模型无法恢复的输入损失。
4. 不同 VAE 的 scaling、时间 padding 和 causal 语义不同，不能只交换权重。

因此视频质量问题可能发生在三个位置：生成器没有生成正确内容，latent decoder 无法还原细节，或者后处理插帧和超分辨率改变了时间一致性。排查时不能只看最终视频。

### 8.4.4 Causal video VAE 的特殊性

若视频要在线生成或逐段延展，编码器和解码器可能需要 causal temporal 结构：当前输出只能依赖当前和过去帧，不能偷看未来。非 causal 编码器可以使用整个窗口，因此离线质量可能更高，但不适合严格的流式延迟约束。

这带来一个容易被忽视的实验差异：离线重建和在线重建并不是同一个任务。系统评估应记录是否允许未来帧、窗口右边界是否 padding，以及延展时是否复用上一窗口的 latent 状态。

## 8.5 Video diffusion：在时空 latent 上学习去噪

### 8.5.1 前向加噪

先只算整段 latent 中的一个数：累计信号比例为 0.64，所以信号系数是 0.8、噪声系数是 0.6；干净值为 0.8，抽到的噪声值为 -0.5。结果为 $0.8\times0.8+0.6\times(-0.5)=0.34$。真实视频里，每个通道、空间位置和帧位置都按同样的规则加噪；这个单数值例子只帮我们跟踪一次运算。

视频 diffusion 的前向过程和图像 diffusion 相同，只是待处理的 latent 多了时间维度。推理时，denoiser（去噪网络）会根据当前带噪表示和条件，逐步估计该怎样去掉噪声。令干净视频 latent 为 $z_0$，时间步为 $t$，噪声为 $\epsilon$，一般关系为：

~~~math
z_t=\sqrt{\bar{\alpha}_t}z_0+\sqrt{1-\bar{\alpha}_t}\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I).
~~~

这里 $\bar{\alpha}_t$ 控制保留多少原始信号。随着噪声增加，杯子和机器人的边缘、身份以及相邻帧间的移动线索会变得难辨；denoiser 要从带噪的时空上下文中恢复它们。

### 8.5.2 训练目标

训练时先从一个干净片段抽取噪声版本，再把文本、历史帧、姿态或动作等条件交给 denoiser，让它猜回加进去的噪声。用 $c$ 表示这组条件，模型的预测记为：

~~~math
\hat{\epsilon}=\epsilon_\theta(z_t,t,c).
~~~

训练程序把模型猜出的噪声与实际加入的噪声逐项比较；偏差越大，损失越大。常见的噪声预测损失为：

~~~math
L_\epsilon=\mathbb{E}_{z_0,t,\epsilon,c}\left[\left\|\epsilon-\epsilon_\theta(z_t,t,c)\right\|_2^2\right].
~~~

也可以预测干净 latent x_0 或 velocity v。关键不是记住某个参数化名称，而是确认训练 target、scheduler 的更新公式和推理时的 prediction type 一致。把预测 epsilon 的模型交给期望 velocity 的 scheduler，系统往往仍然能运行，却会产生严重质量退化。

### 8.5.3 Denoiser 需要同时看空间和时间

图像 U-Net 只需处理二维邻域；视频 denoiser 还要处理：

- 同一帧内相邻区域的空间结构；
- 同一位置跨帧的外观变化；
- 物体移动后新的空间位置；
- 文本或参考图像与时空区域的对应关系。

常见实现路线包括 3D U-Net、二维空间模块加 temporal module、时空 Transformer，以及 latent video 上的 Diffusion Transformer。它们的区别不只是网络名称，还涉及注意力范围、时间位置编码、显存峰值和长视频扩展方式。

### 8.5.4 从图像模型迁移空间知识

[Video Diffusion Models](https://arxiv.org/abs/2204.03458) 展示了把图像和视频数据共同用于扩散训练的路线；[Make-A-Video](https://arxiv.org/abs/2209.14792) 则明确利用大规模文本-图像知识学习“世界长什么样”，再用无文本视频学习“世界如何运动”。这个分工解释了为什么视频模型常从成熟的文生图模型初始化空间模块，再新增或训练时间模块。

迁移的好处是减少视频文本配对数据需求、继承对象和风格知识。风险是图像模型的静态偏置可能被带入视频：模型知道“杯子长什么样”，却不一定知道杯子被推到桌边后会怎样倾倒。

### 8.5.5 CFG 与视频推理成本

用一个视频、24 个采样步和 CFG（classifier-free guidance，无分类器引导）举例：每一步各跑条件与无条件分支，计算账本要记 24×2=48 次“样本级前向等价量”。这不是说框架一定调用了 48 次 Python 函数；如果把两路拼成 batch，实际调用次数可能更少。一般地，采样步数为 $S$、样本数为 $B$、每步执行的条件分支数为 $K$ 时，记账关系是：

~~~math
C_{\mathrm{forward}}=BSK.
~~~

若同一视频有 4096 个 latent token、prompt 有 14 个 token，这 24 步的两个 cross-attention 条件分支在一个 head、一层里的 score cell 约为 2,752,512 个。它只是 query-key 配对数，不是总 FLOPs 或端到端延迟。一般地，每个视频有 $N_z$ 个 latent token，第 $k$ 个分支有 $N_c^{(k)}$ 个条件 token 时，一个 head、一层在全部采样步的配对数近似为：

~~~math
C_{\mathrm{score}}\approx BSN_z\sum_{k=1}^{K}N_c^{(k)}.
~~~

这里的 score cell 是 query-key 位置对的数量，尚未乘以 Transformer 层数和注意力头数。若各层长度不同，总量应按层、头和条件分支求和；空间注意力、时序注意力、窗口注意力和稀疏 attention 也会改变实际计算图。两个分支即使被拼到同一个 batch，score cell 仍要覆盖两套条件输入。以下 demo 采用 batch=1、正负条件 token 数相等、每次只数一个头和一层的简化口径。

CFG 会提高条件遵循，但过大的 guidance scale 可能造成动作僵硬、纹理重复、颜色过饱和和多样性下降。视频中这种副作用更明显，因为每个时间步的过强条件会把不确定的运动压到少数模式。

### 8.5.6 级联空间与时间超分辨率

[Imagen Video](https://arxiv.org/abs/2210.02303) 采用基础视频生成模型与空间、时间超分辨率模型交替组成的级联路线。它的工程直觉是：先在较低分辨率或较短时空尺度解决语义和大运动，再逐级补充空间细节和帧率。

级联路线把一个难问题拆成多个相对可控的问题，但每个阶段都会引入新的误差。如果基础阶段把手的位置生成错了，后面的超分辨率只会把错误变得更清晰；如果插帧模型不理解遮挡，帧率增加可能带来更多不自然的中间帧。

### 8.5.7 一次生成整段视频与关键帧路线

[Lumiere](https://arxiv.org/abs/2401.12945) 的论文摘要强调 Space-Time U-Net 在单次模型处理路径中生成完整时间长度的视频，而不是先生成相距较远的关键帧再做时间超分辨率。两种路线的核心差异是时间依赖在哪里建立：

- 关键帧路线先解决稀疏时间点，再用插值或超分辨率补全中间帧；
- 全时空路线在较早阶段就让不同时间位置相互作用。

前者可能更容易扩展分辨率和时长，后者更有机会直接约束全局运动；但两者都不能自动保证物理正确。架构描述来自论文，不能扩展为“所有同类系统都采用这一实现”。

## 8.6 其他生成路线：离散 token、自回归与混合架构

### 8.6.1 离散视频 token

想象一个非常小的编码器把“手靠近杯子、碰到杯子、杯子移动、杯子停下”压成四个离散代码。模型先预测第一个代码，再根据已经生成的代码逐个预测后续代码；解码器最后把代码序列还原成视频。真实模型会有远多于四个代码，但流程可以概括为：

~~~math
z_{1:N}=Q(E_\phi(X)),\qquad \hat{X}=D_\psi(z_{1:N}).
~~~

其中 $E_\phi$ 是编码器，$Q$ 把连续表示映射成离散 codebook 条目，$D_\psi$ 负责解码。给定条件 $c$ 后，自回归模型按前面已经生成的 token 预测下一个 token：

~~~math
p(z_{1:N}\mid c)=\prod_{i=1}^{N}p(z_i\mid z_{<i},c).
~~~

优点是可以复用语言模型的 next-token 训练范式，条件也容易统一成 token。代价是长视频 token 数可能非常大，自回归生成延迟随序列长度增长，并且 tokenizer 的量化误差会限制最终视频质量。

### 8.6.2 Phenaki 的变量长度思路

[Phenaki](https://arxiv.org/abs/2210.02399) 公开了用离散视频 token 和带时间因果结构的 tokenizer 处理变量长度视频的路线，并使用时间变化的文本提示生成更长的视频。它的重要启发不是某一个产品数字，而是：如果视频表示支持因果时间结构，模型就有机会把“下一段故事”接在已有视频之后。

变量长度并不等于无限长记忆。长序列仍会受到 token 数、误差积累、身份保持和场景状态容量的限制。每个新窗口都只看最近几帧时，模型可能忘记较早发生的物体关系。

### 8.6.3 VideoPoet 的多模态语言模型路线

[VideoPoet](https://arxiv.org/abs/2312.14125) 论文描述了 decoder-only Transformer 处理图像、视频、文本和音频等多模态输入，并以预训练和任务适配的方式组织目标。它代表一种“把多种生成对象变成可被语言模型处理的序列”的思路。

这种统一路线的价值是接口和任务迁移更灵活；风险是不同模态 token 的时间尺度、压缩误差和解码成本并不相同。把图像 token、音频 token 和视频 token 简单拼在一起，不会自动得到稳定的跨模态时钟。

### 8.6.4 混合路线的比较

| 路线 | 状态空间 | 主要优点 | 主要风险 |
| --- | --- | --- | --- |
| latent video diffusion | 连续视频 latent | 画质和空间迁移能力强 | 采样步数多、时间一致性难 |
| 级联 diffusion | 多级空间/时间 latent | 可逐级控制分辨率和帧率 | 级联误差、延迟和系统复杂度 |
| 离散 token 自回归 | codebook token 序列 | 目标统一、易与 LM 结合 | 序列很长、解码慢、量化误差 |
| 时空 DiT | latent patch/token | 统一时空注意力和扩展接口 | 注意力和显存成本高 |
| latent dynamics/world model | 状态 latent 与转移 | 支持预测、动作条件和规划 | 输出不一定是高保真视频，闭环误差难 |

比较模型时应先问“它在什么状态空间中做什么任务”，再谈参数量和生成时长。

## 8.7 文生视频：文本如何约束动作和镜头

### 8.7.1 文本条件比图像 prompt 多一层时间语义

图像 prompt 主要描述对象、属性、关系、构图和风格。视频 prompt 还要描述：

- 谁在动；
- 动作的起点、方向、速度和终点；
- 摄像机是固定、平移、旋转还是推进；
- 场景变化发生在什么时候；
- 哪些对象应该保持不变。

例如“一个红色纸飞机从桌面左侧飞到右侧，镜头缓慢向前推进”包含至少两个运动主体：纸飞机和摄像机。若没有明确区分，模型可能让桌面移动、纸飞机静止，或者让镜头运动和物体运动叠加成不可解释的结果。

### 8.7.2 文本不能精确表达所有轨迹

文字适合表达语义意图，不擅长给出每一帧的位置约束。对精确动作，应加入姿态序列、深度图、分割 mask、摄像机轨迹、光流或参考视频。文本和结构条件之间可能发生冲突，例如文本要求“手臂抬起”，姿态序列却要求手臂下垂；系统需要规定哪个条件优先，或对冲突样本拒绝生成。

### 8.7.3 文生视频的最低评估样本

一个不应只展示漂亮样片的评估集，至少包含：

1. 单主体平移动作，用于检查运动方向和速度。
2. 关节动作，用于检查人体结构和脚接触。
3. 物体交互，用于检查接触、遮挡和持久性。
4. 摄像机运动，用于区分主体运动和视角运动。
5. 多对象关系，用于检查对象身份和相对位置。
6. 时间顺序指令，用于检查先后关系。

这些样本应把“画面是否漂亮”和“约束是否满足”分开打分。

## 8.8 图生视频与参考视频编辑

### 8.8.1 图生视频的条件分工

图生视频以一张图片作为初始外观锚点，再用文本或运动条件让场景发生变化。可以把条件分成三类：

1. 外观条件：人物、服装、颜色、背景和构图。
2. 运动条件：姿态、轨迹、光流或摄像机路径。
3. 变化范围：哪些区域可以动，哪些区域必须保持。

如果只给初始图片和一句“让它动起来”，模型需要自己猜测运动，身份保持和动作自然度都更不稳定。

### 8.8.2 噪声强度与保持率

把同一张机器人和杯子的照片分别用较低、较高的去噪强度生成视频：较低强度通常更贴近原图，但动作可能不够明显；较高强度通常给模型更多改动空间，却更容易改变杯子、手臂或桌面。应在固定 checkpoint、seed 和其余设置时比较“主体保持率”和“动作达到率”，并按具体 pipeline 核对 strength 的定义。可以把两项目标的折中抽象写成：

~~~math
Q_{\mathrm{total}}(s)=\lambda_{\mathrm{keep}}Q_{\mathrm{keep}}(s)+\lambda_{\mathrm{motion}}Q_{\mathrm{motion}}(s),
~~~

其中 s 是 strength，Q_keep 衡量主体和背景保持，Q_motion 衡量运动是否足够，两个权重取决于任务。广告产品更重视主体和文字保持，舞蹈生成更重视动作幅度。

### 8.8.3 视频到视频和局部编辑

视频编辑还需要 mask、参考帧和跨帧约束。单帧 inpainting 逐帧独立处理会产生纹理闪烁；把整段视频一次性送入模型又会提高显存和数据要求。滑窗编辑要处理窗口边界：

- 相邻窗口的重叠区域是否使用相同条件；
- 两个窗口的 latent 如何融合；
- 物体在窗口边缘发生遮挡时，状态如何传递；
- 后处理是否改变音视频同步。

一个成功的编辑系统应同时报告编辑区域的遵循度和非编辑区域的保持率，不能只看编辑区域是否变成目标风格。

## 8.9 条件控制：姿态、深度、摄像机与音频

### 8.9.1 结构条件的价值

文本告诉模型“想要什么”，结构条件告诉模型“在哪里以及如何变化”。常见条件包括姿态序列、深度序列、边缘、分割、光流、摄像机轨迹和音频节拍。

条件通常通过下面三种方式进入模型：

1. 与视频 latent 或 patch embedding 拼接。
2. 经过 encoder 后进入 cross-attention。
3. 通过 adapter、残差分支或控制网络注入中间层。

每种方式都需要定义时间对齐。若视频为 r_v fps、姿态为 r_p fps，映射关系不能只用数组下标相等，而应使用时间戳或明确的重采样策略。

### 8.9.2 条件对齐公式

摄像头是 24 fps，姿态跟踪器每 0.1 秒输出一个点。时间戳约为 0.0833 秒的帧，若姿态横坐标在 0 秒时为 0 像素、0.1 秒时为 10 像素，线性插值应得到约 8.33 像素，而不是拿同下标的姿态样本。先按真实时间戳找最近的条件点，关系可写为：

~~~math
j^*(t)=\arg\min_j|\sigma_j-\tau_t|.
~~~

对于连续坐标，可用相邻两个姿态点按时间做线性插值：

~~~math
c(\tau_t)=\frac{\sigma_{j+1}-\tau_t}{\sigma_{j+1}-\sigma_j}c_j+\frac{\tau_t-\sigma_j}{\sigma_{j+1}-\sigma_j}c_{j+1}.
~~~

变量 $c_j$ 可以是二维姿态坐标、深度或摄像机参数。上面的例子中，插值权重是 $0.0833/0.1\approx0.833$，所以横坐标约为 8.33 像素。插值可对齐平滑轨迹，但不能修复条件本身的错误或遮挡。生产数据还要记录时间戳时钟、单位、重采样方法和延迟。

### 8.9.3 多条件冲突

条件越多不一定越好。文本可能要求“静止的雕像”，摄像机轨迹要求快速推进，姿态条件又要求雕像抬手。系统应定义优先级、置信度或冲突损失，而不能把多个条件无说明地叠加。

一种教学性的加权目标可以写为：

~~~math
L_{\mathrm{cond}}=\lambda_tL_{\mathrm{text}}+\lambda_sL_{\mathrm{structure}}+\lambda_mL_{\mathrm{motion}}.
~~~

lambda_t、lambda_s 和 lambda_m 不是普适的最佳超参数。它们表示不同条件的相对重要性，需要在目标数据和任务上通过消融验证。增加权重可能提高某一条件的遵循，却损伤另一个条件或降低多样性。

## 8.10 时序一致性：应该稳定什么、允许变化什么

### 8.10.1 闪烁

看机器人推杯子的片段时，机器人和杯子应移动，桌面背景的颜色通常不应忽明忽暗。先只在固定背景区域比较相邻帧的亮度；对该区域的帧级统计量 $b_t$，一个简单变化指标是：

~~~math
F_{\mathrm{flicker}}=\frac1{T-1}\sum_{t=2}^{T}|b_t-b_{t-1}|.
~~~

它适合做教学和回归测试，不适合单独判断真实闪烁。镜头本来就有闪光、光照变化或快速运动时，b_t 的变化可能是正确的。更可靠的做法是对背景区域、主体区域和全画面分别测量，并用光流或跟踪结果区分真实运动。

### 8.10.2 身份漂移

如果第 12 帧的机器人突然换成另一种颜色或轮廓，项目团队需要把它和正常的姿势变化区分开。可以先在每帧检测并裁出机器人，再比较相邻裁图的特征向量；第 $t$ 帧的特征记为 $e_t$，相邻帧余弦相似度为：

~~~math
s_t=\frac{e_t^\top e_{t-1}}{\|e_t\|_2\|e_{t-1}\|_2}.
~~~

一段视频里某几帧的突变可能被平均值藏住，因此还可报告低分位数或最小相似度：

~~~math
S_{\mathrm{id}}=\min_{t=2,\ldots,T}s_t.
~~~

但 embedding 相似度只反映所选特征空间的相似程度。如果主体检测错位、相邻帧没有对应主体，或者特征编码器本身忽略了服装细节，这个指标都会误导。因此身份保持应配合跟踪成功率、属性准确率和人工抽检。

### 8.10.3 运动平滑度

假设杯子中心在连续四帧中向右移动 10、12、14、16 个像素：每帧变化都是 2 像素，说明轨迹在这个窗口里匀速；若位置是 10、12、17、20，则速度变化为 2、5、3，出现了运动跳变。对主体中心或关键点位置 $p_t$，一阶和二阶差分可用来概括速度变化：

~~~math
v_t=p_t-p_{t-1},\qquad a_t=p_{t+1}-2p_t+p_{t-1}.
~~~

把二阶差分的大小在片段内求平均，可得到一个粗略的跳变指标：

~~~math
M_{\mathrm{smooth}}=\frac1{T-2}\sum_{t=2}^{T-1}\|a_t\|_2.
~~~

这个指标越小通常越平滑，但“平滑”也不是“自然”。一辆车在转弯或碰撞时确实会有较大的加速度。评估应把物理场景和运动意图纳入解释。

### 8.10.4 纹理、几何与文字保持

时序失败可以按层次拆分：

- 颜色和纹理漂移：物体还在，但表面细节跳变；
- 几何漂移：轮廓、关节或物体结构逐渐变形；
- 关系漂移：物体之间的距离、遮挡和接触关系变化；
- 语义漂移：人物、服装、文字或事件身份改变。

不同层次需要不同观测。像素差对摄像机运动很敏感，光流对遮挡和纹理重复敏感，检测器对小目标和错误检测敏感。一个指标不能替代整套诊断。

### 8.10.5 物体持久性和遮挡

杯子若有 5 帧被机器人手臂挡住其中 2 帧，简单可见帧比例是 3/5。这个数只说明画面里看得见几帧，不能说明它再次出现时还是原来的杯子。用 $q_t$ 记录每帧是否可见或检测置信度，可写成：

~~~math
P_{\mathrm{visible}}=\frac1T\sum_{t=1}^{T}q_t.
~~~

它只能表示可见，不表示被遮挡后重新出现的物体仍然是同一个物体。更严格的测试应构造“物体被柱子遮挡后再次出现”的样本，比较遮挡前后的颜色、形状、位置和身份 embedding，并检查模型有没有凭空生成第二个物体。

### 8.10.6 主体运动与摄像机运动

“物体向前移动”和“摄像机向物体推进”可能产生相似的像面变化。区分两者需要：

1. 多个背景点的共同运动；
2. 深度或视差线索；
3. 摄像机轨迹条件；
4. 主体相对背景的运动；
5. 任务要求的动作语义。

只用主体中心轨迹，无法判断运动的物理原因。视频模型如果只学到二维表面变化，可能在镜头移动时让背景和主体以同一深度速度运动，导致空间结构不可信。

## 8.11 让时间一致性变好的方法与代价

### 8.11.1 时序注意力和 3D 卷积

时序 attention 让某一帧的表示访问其他帧；3D 卷积在局部时间窗口内聚合空间和时间邻域。两者都能引入跨帧信息，但注意力的成本通常随时间 token 数平方增长，3D 卷积的感受野则受核大小和层数限制。

一种工程折中是空间 attention 与时间 attention 分解：先在每帧内建模空间，再沿同一空间位置或局部窗口建模时间。这样降低计算，但可能弱化快速移动物体跨空间位置的关联。

### 8.11.2 光流、深度和姿态条件

外部运动条件能减少模型自行猜测轨迹的负担。光流提供像素运动，深度提供相对距离，姿态提供人体骨架。它们都是观测或估计，不是绝对真值：光流会在遮挡和无纹理区域失败，深度估计会有尺度和边界误差，姿态检测会漏检关节。

如果把错误条件强制注入模型，输出可能比无条件生成更不自然。因此要把条件置信度传给模型，或在评估中单独测试条件噪声鲁棒性。

### 8.11.3 一致性损失

若杯子按光流从左向右移动，先把前一帧的杯子特征按估计位移移到下一帧，再比较两帧中对应位置的特征。相邻时刻一致性损失可以示意为：

~~~math
L_{\mathrm{temp}}=\sum_{t=1}^{T-1}\left\|h_{t+1}-W_{t\rightarrow t+1}(h_t)\right\|_1.
~~~

把这项要求与原有去噪目标合在一起，可写成：

~~~math
L=L_{\mathrm{diff}}+\lambda_{\mathrm{temp}}L_{\mathrm{temp}}.
~~~

这个目标的风险是过度平滑：模型为了降低一致性损失，可能把本来应该变化的纹理和动作压平。lambda_temp 需要通过动作保真度、身份保持和多样性的联合评估选择。

### 8.11.4 长上下文和记忆

增加时间窗口可以让模型看到更长的上下文，但不自动解决长期漂移。窗口变长后，token 数和注意力成本增加；模型还可能把早期细节压缩得过于粗糙。工程系统经常使用摘要 latent、关键帧、对象状态或记忆 token 传递长期信息。

记忆必须区分“可见历史”和“推断状态”。如果模型把一个错误的身份或位置写入记忆，后续窗口会不断重复这个错误。应记录记忆更新规则，并用遮挡、回到旧场景和长时间身份测试它。

## 8.12 长视频：时间长度带来的新问题

### 8.12.1 误差如何累积

如果杯子中心每一步预测都会偏 0.02 个归一化单位，且模型不断把自己的预测当下一步输入，5 步后就可能偏出约 0.1；实际误差还会被动力学放大或衰减。这个加和只是帮助建立“误差会沿 rollout 传播”的直觉：

~~~math
E_k\lesssim \sum_{i=1}^{k}e_i.
~~~

实际误差可能因为系统稳定性衰减，也可能因为非线性动力学放大；公式不是定理，而是提醒我们不能用 2 秒视频的表现直接外推 2 分钟视频。

### 8.12.2 分块生成与窗口拼接

例如每个窗口生成 16 帧，相邻窗口重叠 4 帧：第二个窗口从第 12 帧开始。重叠区能给拼接提供共同上下文，但这 4 帧也会重复计算。若窗口长度为 $L$、重叠为 $O$，第 $j$ 个窗口起点为：

~~~math
k_j=j(L-O).
~~~

重叠区域可以使用 latent 融合、关键帧约束、特征匹配或选择一个窗口的结果。拼接失败常表现为：

- 人物在边界处换脸；
- 背景纹理出现接缝；
- 运动速度突然变化；
- 音频与画面时间偏移。

窗口重叠越大，保持上下文的机会越多，但计算重复也越多。必须同时记录有效视频长度和重复计算量。

### 8.12.3 层级生成

故事型长视频可以分成：

1. 事件或脚本层：决定先后关系和角色。
2. 镜头层：决定场景、机位、持续时间和转场。
3. 运动层：决定主体轨迹、姿态和交互。
4. 画面层：生成具体视频帧和细节。

层级生成有利于控制和编辑，但上层计划与下层画面之间会出现语义丢失。若脚本要求“杯子被放在桌面右侧”，镜头规划和视频生成都要保留这个关系；只生成互相漂亮的镜头并不能保证故事连续。

### 8.12.4 长视频的存储和评估成本

评估 10 秒视频和评估 10 分钟视频的成本不只是线性增加。长视频需要人工观看更久，错误可能只在末尾出现，且多段动作的组合会产生新的失败模式。应分开报告：短窗口质量、跨窗口一致性、长程事件保持、单位时长推理成本和人工审核时间。

## 8.13 World model：从生成未来画面到预测状态转移

### 8.13.1 最小状态转移模型

回到桌面：模型需要保留杯子位置、运动状态和桌边关系；机器人执行“向右推”后，杯子可能移动一段距离；摄像头再把新状态拍成一帧。把“动作怎样改变状态”和“状态怎样变成观察”分开，能避免只拟合画面却说不清动作后果。令 $s_t$ 表示环境状态、$a_t$ 表示动作、$o_t$ 表示观察：

~~~math
s_{t+1}\sim p_\theta(s_{t+1}\mid s_t,a_t),\qquad o_t\sim p_\theta(o_t\mid s_t).
~~~

s_t 不一定是像素，可以是压缩 latent、对象状态或机器人的内部状态；o_t 是摄像头、传感器或视频帧实际看到的结果。这样写把“世界如何变化”和“观察如何产生”分开。

对被动视频生成，条件 a_t 可能不存在，或者被文本、摄像机轨迹和隐式运动条件替代。对机器人和自动驾驶，a_t 是实际可执行的转向、速度、抓取或控制信号。

### 8.13.2 视频生成与 world model 的交集

视频生成模型学习的是某种 p(X_future | X_history,c)。如果它在历史视频、条件和长期时间上表现良好，说明内部可能包含部分动态规律。但这仍可能只是观测分布的拟合：

- 它可以生成训练数据中常见的动作，却无法处理未见过的动作组合；
- 它可以让球“看起来像在滚”，却无法预测改变地面坡度后的结果；
- 它可以根据文字生成“机器人拿起杯子”，却不接受真实控制信号；
- 它可以在开放环预测里正确，却在把自身预测作为下一步输入后迅速漂移。

因此“world model”不能只根据输出视频的视觉逼真度命名。

### 8.13.3 表示是否包含控制所需信息

想象两张画面几乎一样的桌子：一张表面干燥，另一张很滑。若编码器把它们都压成同一个 latent，机器人给杯子同样的轻推，杯子却会滑出不同距离。对画面生成，两个 latent 可能足够相似；对规划，动作后果必须能区分。这种“同一表示、不同结果”的状态混叠可写为：

~~~math
E(s_t)=E(s'_t),\qquad p(o_{t+1}\mid s_t,a_t)\ne p(o_{t+1}\mid s'_t,a_t).
~~~

这里 E 是编码器。对生成画面而言，两个状态看起来很像可能没有问题；对控制而言，隐藏的摩擦、物体重量、电量或碰撞关系可能决定动作结果。评估 world model 时必须设计能区分这些状态的任务，而不能只看重建误差。

### 8.13.4 部分可观测环境与 belief state

机器人手臂暂时挡住杯子时，摄像头不知道杯子是否已滑到桌边。系统可以保留“杯子仍在原地”的可能性和“杯子已移动”的可能性，而不是强行猜成一个确定位置。这组带不确定性的状态估计叫 belief state，记作 $b_t$：

~~~math
b_t(s)=p(s_t=s\mid o_{\leq t},a_{<t}).
~~~

收到“向右推”动作后，系统先预测可能的新位置，再用下一帧观测调整这些可能性的权重。离散状态下的更新可写为：

~~~math
b_{t+1}(s')\propto p(o_{t+1}\mid s')\sum_s p(s'\mid s,a_t)b_t(s).
~~~

这说明“记住最近一帧”不一定等于理解世界。被遮挡的物体、未观察到的速度和隐藏障碍都需要以不确定状态保留，而不是直接猜一个确定答案。

## 8.14 World model 的训练路线

### 8.14.1 像素重建型路线

最直观的路线预测未来像素或解码后的观测。优点是输出可视化，错误容易被人发现；缺点是像素损失会把多个合理未来平均成模糊结果，也会把与任务无关的纹理纳入训练目标。

像素重建适合检查外观和可视化，但不一定能学到可规划的状态。一个机器人只关心“抓取是否成功”，不需要精确预测每根背景草叶的颜色。

### 8.14.2 latent dynamics

如果规划器不需要每一步都重建像素，可以把杯子位置、速度和桌边关系压缩为 $z_t$，直接预测“向右推”后的 latent 状态，再把预测用于选动作：

~~~math
z_{t+1}\sim p_\theta(z_{t+1}\mid z_t,a_t).
~~~

解码器可只用于可视化，不必参与每一步规划。这样更节省计算，也更容易在任务相关空间中学习，但 latent 的语义可能不透明，且编码器如果丢失了碰撞和接触信息，后续 dynamics 无法补回。

### 8.14.3 JEPA 类预测型表征

JEPA 类方法在表征空间预测被遮挡或未来内容，而不要求逐像素重建。它的优势是可以把训练信号集中在更抽象的结构和时空关系上，减少对纹理细节的依赖。

[V-JEPA 2](https://arxiv.org/abs/2506.09985) 的论文摘要报告了从大规模视频和图像自监督预训练，再用少量机器人视频训练 latent action-conditioned world model 的路线，并展示理解、预测和机器人规划实验。这里可以支持的结论是论文公开了这种训练范式和实验；不能据此断言任意视频生成模型都已经具备同等的机器人规划能力，也不能把论文实验结果替代目标设备上的安全验证。

### 8.14.4 Dreamer 类 imagined rollout

[World Models](https://arxiv.org/abs/1803.10122) 展示了在压缩空间和动态模型中学习环境，并在模型产生的“梦境”中训练策略的早期路线。[DreamerV3](https://arxiv.org/abs/2301.04104) 则代表在学习到的世界模型中想象未来并改进策略的系统。

“在模型内部想象”可以降低真实环境交互成本，但模型错误会污染策略。如果 world model 没有表示某个危险后果，策略可能在 imagined rollout 中表现很好，部署后却失败。真实环境回放、分布外测试和安全约束不可省略。

## 8.15 Rollout、规划与闭环验证

### 8.15.1 多步 rollout

玩具位置状态中，起点为 0，模型预测向右移动后到达 0.2，但真实位置其实是 0.18。开放环下一步仍输入真实的 0.18；闭环 rollout（把模型自己的预测继续当作下一步输入）则会输入自己的 0.2，因此第一步 0.02 的误差会影响下一步。给定初始状态和动作序列，递推过程一般写成：

~~~math
\hat{s}_{t+1}=F_\theta(s_t,a_t),\qquad
\hat{s}_{t+k}=F_\theta(\hat{s}_{t+k-1},a_{t+k-1}).
~~~

第 k 步误差可用真实状态 s_{t+k} 和预测状态比较：

~~~math
E_k=d(\hat{s}_{t+k},s_{t+k}).
~~~

距离 d 要匹配任务。像素 MSE 可能不适合抓取任务，应该同时测物体位置、碰撞、目标达成或控制误差。

### 8.15.2 开放环与闭环

开放环评估把真实历史状态持续提供给模型，只测下一步或固定未来的预测。它可以回答“模型能否预测给定真实历史”，但不测误差反馈。

闭环评估让模型使用自己的预测继续 rollout，或让规划器根据模型预测选择下一个动作，再把动作送入环境。闭环才接近控制系统，但实验成本更高，也更容易暴露累积误差。

最小的评估矩阵应包含：

| 评估方式 | 输入 | 能回答的问题 | 不能回答的问题 |
| --- | --- | --- | --- |
| 单步开放环 | 真实历史与动作 | 短期预测是否准确 | 长期误差是否爆炸 |
| 多步开放环 | 真实起点和动作序列 | 固定 horizon 的预测能力 | 模型误差反馈下的行为 |
| 闭环 rollout | 模型自身预测 | 累积误差和稳定性 | 真实环境安全性仍有限 |
| 规划闭环 | 模型预测加动作选择 | 是否支持任务决策 | 未覆盖的真实风险 |
| 真实环境测试 | 传感器和实际动作 | 部署行为 | 不能仅用少量成功替代全面验证 |

### 8.15.3 模型预测控制

把杯子从位置 0 推到目标位置 1，往前看两步。候选 A 是每步推 0.6、再推 0.4，预测经过两步到达 1；候选 B 是推 0.8、再推 0.8，虽然第一步离目标更近，第二步却会越过目标。按下述代价，A 的总成本是 0.212，B 是 0.528，所以先选 A；控制器只执行第一步 0.6，重新观察杯子后再规划。这个“预测候选后果、只执行一步、观察后重算”的流程就是模型预测控制（MPC）。一般目标可写成：

~~~math
\min_{a_{t:t+H-1}}
\mathbb{E}\left[\sum_{k=0}^{H-1}\ell(\hat{s}_{t+k},a_{t+k})\right]
\quad\text{subject to}\quad
\hat{s}_{t+k+1}=F_\theta(\hat{s}_{t+k},a_{t+k}).
~~~

H 是规划 horizon，ell 是任务代价。若模型不确定性重要，应把期望风险、碰撞概率或最坏情况约束加入目标。一个只优化生成画面美观度的 world model 不能直接替代这个控制目标。

在这个玩具例子里，状态更新为 $x_{k+1}=x_k+a_k$，起点 $x_0=0$，目标 $x^*=1$，规划两步；每步代价定义为 $\ell(x_k,a_k)=(x_{k+1}-x^*)^2+0.1a_k^2$。候选 A 的位置为 0.6、1.0，代价分别为 0.196 和 0.016，总计 0.212。候选 B 的位置为 0.8、1.6，代价分别为 0.104 和 0.424，总计 0.528。模型选择 A，但控制器只执行第一步 $a_0=0.6$；观察新位置后再重新规划。这个玩具模型没有障碍、不确定性和感知误差，只演示 MPC 如何把未来代价纳入当前动作选择。

## 8.16 物理一致性：视觉合理不等于因果正确

### 8.16.1 物理一致性的层次

视频物理评估可以按层次组织：

1. 几何层：物体轮廓、尺度、遮挡和透视。
2. 运动层：速度、加速度、关节约束和接触。
3. 动力学层：重力、碰撞、摩擦和弹性。
4. 因果层：动作是否产生正确后果，改变条件后结果是否随之改变。

画面看起来连续只说明部分几何和运动约束可能满足，不足以证明动力学或因果层正确。

### 8.16.2 具体失败模式

常见的失败包括：

- 手指穿过杯壁却没有改变轨迹；
- 球滚过桌边后悬空或瞬移；
- 人物脚步移动但脚底没有与地面接触；
- 物体被遮挡后重新出现时质量、形状或颜色改变；
- 液体流动方向与容器倾角不一致；
- 镜头推进时远近物体的相对速度不符合透视；
- 物体被推动后没有反作用，或者反作用方向错误。

这些错误很难用单一 FVD 或图文相似度发现，需要对象级标注、物理规则、人工判断和反事实样本。

### 8.16.3 反事实测试

反事实测试改变一个条件，只观察与该条件相关的结果是否改变。例如：

1. 保持场景和物体不变，只把地面坡度从 0 度改为 10 度。
2. 保持动作不变，只把球的初始位置向左移动。
3. 保持镜头不变，只改变施力方向。
4. 让物体暂时被遮挡，再要求它从另一侧出现。

测试重点不是生成画面是否相似，而是相似的部分应保持、受干预的部分应变化、变化方向应符合任务规则。这种评估比“看一段样片”更接近对 world model 的检验。

2026 年公开的《World Models’ Last Exam in Physics》给出了一个更系统但仍有限制的物理一致性评测：它包含 40 项受控任务，覆盖力学、光学、流体力学、热学与相变、电磁学、表面张力六个领域；每项由初始图像、生成提示和预定义物理判据组成，评测器结合任务可观测性筛选与任务专属的定量物理测量，不依赖参考视频即可检查可观察物理关系。作者报告在 8 个视频生成模型、1,280 段视频上普遍存在持续物理不一致，且任务间差异大，最佳模型总体得分 57.76/100；并在物理关系已知的合成视频上验证测量模块在受控条件下的有效性。该基准把物理一致性拆成可观察、可量化的判据，适合诊断而非宣称模型已理解全部物理；它只覆盖其任务/领域/判据和受测模型，不能直接推出机器人控制安全、真实世界长期预测或通用 world model 能力。

## 8.17 视频生成评估：从分布指标到任务指标

### 8.17.1 FVD 的定义和限制

[FVD（Fréchet Video Distance）v2](https://arxiv.org/abs/1812.01717v2) 把真实视频和生成视频送入视频特征提取器，比较两组特征的整体分布。先看一维玩具数值：真实视频特征的均值为 1、方差为 4；生成视频特征的均值为 2、方差为 1。均值差贡献 1，方差差贡献 1，总距离为 2。这里的 2 只是手算示例，不是任何模型的真实 FVD 分数。

真实特征是高维向量，不能只比较一个均值和方差。令两组特征均值为 $\mu_r,\mu_g$、协方差矩阵为 $\Sigma_r,\Sigma_g$，其矩阵形式的 Fréchet 距离为：

~~~math
\mathrm{FVD}=\|\mu_r-\mu_g\|_2^2+\mathrm{Tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right).
~~~

原论文使用在 Kinetics 数据上预训练的 I3D 视频特征，并比较 logits 和最后 pooling 层等表示；不同特征会改变距离所观察的内容。FVD 因而依赖特征网络及其权重、抽取层、样本数、视频长度、预处理和随机种子。因为公式比较的是两组特征的总体统计，它本身不会给出某条视频违反了哪条 prompt，也不能单独回答“这段视频是否逐帧保留了输入人物”；这是由聚合口径带来的评估边界。报告 FVD 时应同时写清特征网络、特征层、采样设置和数据切分，并配合逐样本条件遵循或身份保持指标。

### 8.17.2 文本遵循与组合关系

视频文本评估至少要拆成：

- 对象是否出现；
- 属性是否正确；
- 数量是否正确；
- 空间关系是否正确；
- 动作是否发生；
- 时间顺序是否正确；
- 镜头描述是否遵循。

一个通用的视频-文本 embedding 分数可以反映整体相似度，但不适合替代关系和顺序测试。对于“红球在蓝球左边并绕过它”这样的 prompt，应使用对象跟踪和事件判定，而不是只测整段视频与文本的一个相似度。

### 8.17.3 从 benchmark 维度走到任务协议

[VBench v1](https://arxiv.org/abs/2311.17982v1) 把视频生成质量拆成多个相对独立的维度，例如主体身份一致性、运动平滑度、时间闪烁和空间关系，并使用专门的 prompt 与评估方法。后续 [VBench-2.0 v2](https://arxiv.org/abs/2503.21755v2) 将内在忠实度组织为人体保真度、可控性、创造性、物理合理性和常识符合性五类、18 项细粒度能力。两者都体现了把“视频质量”拆成可诊断子问题的思路；VBench-2.0 的论文也报告通用 VLM 在人体解剖与运动、物体计数和三维理解上存在评估盲点，因此模型级排序对齐不等于每条视频的自动评分都可靠。

benchmark 要按它的输入和测量目标来选，而不能把分数当作同一量纲横向排名：

| 要回答的问题 | 协议例子 | 能测到什么 | 适用边界 |
| --- | --- | --- | --- |
| 文本条件是否在多种视频属性上兑现 | [VBench-2.0](https://arxiv.org/abs/2503.21755v2) 将忠实度分为五类、18 项能力 | 人体保真度、可控性、物理合理性与常识符合性等分项 | 分项和评估器属于该 benchmark；自动 VLM 评分需人工校准，不能替代产品自己的提示集。 |
| 多轮动作、视角或场景编辑后是否保持可交互一致 | [WBench](https://arxiv.org/abs/2605.25874v1) 用 289 个案例、1,058 轮交互覆盖导航、主体动作、事件编辑和视角切换 | 视频质量、场景/交互遵循、一致性与物理符合度 | 结果受其接口、视频生成器和评分器约束；交互 benchmark 不等于真实环境闭环控制。 |
| 生成视频是否遵守可观测的物理关系 | [PVBench](https://arxiv.org/abs/2610.26711v1) 从对象姿态、尺度、运动等构造测量；[World Models’ Last Exam in Physics](https://arxiv.org/abs/2610.08791v1) 用受控任务区分可观测性筛查与物理量测量 | 前者组织 600 个提示、7 个领域和 46 个维度；后者使用 40 个任务覆盖 9 类可观测现象 | 物理估计依赖跟踪、分割和标定；画面不可见或无法测量的状态应标为未知，不能推成物理正确。 |
| 指定关键帧是否按存在、外观、顺序和时点执行 | [KeyFrame-Compass](https://arxiv.org/abs/2607.14202v1) 的 386 个样例使用六类关键帧执行指标 | 关键帧存在、外观保真、顺序、时间定位、持续性和唯一性 | 只适用于关键帧条件视频，不代表普通 T2V 的总体能力。 |

这些工作不是可直接互换的总榜：每个分数都绑定 prompt、输入条件、模型快照、预处理、评估器和分母。它们提供的是任务设计和诊断维度；商业广告、教育演示、机器人仿真和电影镜头仍需加入自己的业务切片。对于控制型 world model，还要把单步预测、开放环 rollout、闭环规划和真实环境验证分开报告。

### 8.17.4 人工评估和统计不确定性

人工偏好可以捕捉自动指标难以表达的自然度和连贯性，但也会受到 prompt、展示顺序、视频长度、屏幕和标注者经验影响。应记录：

- 评分标准和示例；
- 标注者数量与训练；
- pairwise 还是独立打分；
- 失败原因标签；
- 置信区间或标注一致性。

如果两个版本的偏好差异很小，不应只因为总票数略高就宣称能力提升。长视频还需要按时间段统计错误出现位置，避免短开头掩盖末尾崩溃。

### 8.17.5 一个实际评估表

| 维度 | 样本问题 | 观测方式 | 失败后果 |
| --- | --- | --- | --- |
| 空间画质 | 细节和文字是否清楚 | 人工、感知指标、OCR | 不可读或不可用 |
| 条件遵循 | 对象、属性、关系是否满足 | 检测、跟踪、事件判定 | 任务失败 |
| 身份保持 | 主体是否始终相同 | 跟踪、embedding、属性检查 | 角色和商品漂移 |
| 时间一致 | 是否闪烁和跳变 | 局部区域指标、人工 | 观看不适、编辑失败 |
| 运动自然 | 轨迹和姿态是否合理 | 关键点、光流、人工 | 动作不可信 |
| 物理与因果 | 接触和干预后果是否合理 | 规则、仿真、反事实 | 控制风险 |
| 安全与来源 | 是否滥用身份或伪造证据 | 审核、provenance、人工 | 合规和社会风险 |
| 成本 | 延迟、显存、单位时长成本 | 线上日志和硬件实测 | 无法部署 |

## 8.18 视频生成和机器人、自动驾驶的关系

### 8.18.1 共同点

视频生成和具身系统都需要建模未来：车辆下一秒的位置、行人是否穿越、机械臂动作是否导致物体移动。二者都受时空表示、遮挡、长程记忆和不确定性影响。

视频模型可以为具身系统提供预训练的视觉动态表示、数据增强或候选未来；world model 可以用生成的观察帮助规划器比较不同动作序列。

### 8.18.2 关键差异

控制系统必须面对真实动作的后果和安全约束。它至少需要：

1. 状态估计和传感器同步；
2. 可执行动作接口；
3. 目标、奖励或代价函数；
4. 碰撞和安全边界；
5. 实时反馈和故障处理；
6. 真实环境或高保真仿真验证。

视频生成器通常只需输出一条视觉序列，不必保证动作可执行，也不必提供对真实环境的反事实响应。因此不能因为一个视频模型能生成“汽车避开行人”的画面，就把它当成自动驾驶控制器。

### 8.18.3 从开放环样片到闭环系统

一个可操作的迁移路径是：

1. 用真实视频检查短期状态预测。
2. 加入动作条件，检查不同动作是否得到不同后果。
3. 在仿真器中做多步 rollout 和规划。
4. 用分布外场景和故障传感器测试不确定性。
5. 以极低风险和人工监督方式进入真实环境。

每一步都应保存失败轨迹，而不是只保留成功演示。安全性来自对失败的覆盖，不来自少量漂亮样片。

## 8.19 安全、版权与生成内容来源

### 8.19.1 视频风险为什么更难处理

视频同时包含图像、动作、声音、身份和时间因果，误导性更强。风险包括：

- 未经同意的肖像或声音模仿；
- 伪造新闻、监控和证据；
- 暴力、违法或危险行为的生成；
- 训练数据中的隐私和版权问题；
- 生成视频与真实记录混淆；
- 长视频中局部高风险内容逃过抽检。

### 8.19.2 纵深防护

安全系统应覆盖输入、生成过程、输出和发布环节：

1. 输入 prompt、参考图和身份授权检查。
2. 生成过程中对高风险条件和中间结果采样检查。
3. 输出视频做画面、音频、文字和身份风险审核。
4. 通过 provenance 或内容凭证记录生成来源和编辑历史。
5. 对高风险人物、真实事件和证据场景设置更严格的人工复核。
6. 记录模型版本、输入、seed、编辑操作和发布人。

水印或 provenance 有助于追踪来源，但不能替代内容真实性判断。水印可能被裁剪、转码或重新录制，来源记录也不能证明视频中的事件真实发生。

### 8.19.3 安全评估也要测时间维度

不能只审核第一帧。应测试：

- 风险对象是否在后续帧才出现；
- 身份和声音是否在中途切换；
- 局部编辑是否绕过整体审核；
- 拼接窗口是否丢失安全标签；
- 音画是否在后期错配造成误导。

对长视频，抽样策略、关键帧密度和事件级扫描都应成为系统配置的一部分。

## 8.20 可运行的 token、时序与 rollout 审计

下面的 demo 不生成视频，也不声称能测真实物理。它只用标准库计算三类可复核量：时空 token 和 latent 的算术成本、简化的时序质量指标，以及一个线性状态转移模型的 rollout 误差。frames 中的数值是人工构造的教学轨迹，不能当作模型评测结果。

读代码时先看三个位置即可：`config` 是完整视频的帧数、尺寸和压缩设置；`frames` 是人工写出的五帧机器人轨迹；`report` 汇总 token、latent、身份、亮度和 rollout 的计算结果。其余函数主要负责输入检查。它没有加载 checkpoint、读视频文件或调用生成模型，所以结果只能核对算术和报告逻辑。

代码中 `config["frames"]` 表示完整视频用于成本估算的帧数，`frames` 列表表示一段较短的人工指标窗口。二者有意分开：真实系统可以对完整视频分窗口计算身份、亮度和运动指标，但不能把一个 5 帧窗口的合格结果写成 16 帧视频整体合格。由于本 demo 还计算身份变化和二阶运动差分，指标窗口至少需要 3 帧；报告会显式输出窗口长度，并检查它没有超过完整视频长度。

演示中的 `use_cfg` 明确控制是否计入两路条件分支；`denoiser_sample_forward_equivalents` 统计每个样本的分支前向等价量，不猜测框架把分支拼接后实际调用了几次。`cross_attention_score_cells_one_head_layer` 假定每个分支的提示长度都等于 `prompt_tokens`，并且只统计一个 attention 头和一层 cross-attention。

代码状态：**已验证**（2026-11-12；Python 3.12.9；仅使用标准库）。

此 demo 的帧数、尺寸、patch、压缩率和 token 数必须是正整数；时间质量计算中的数值必须是有限实数；`use_cfg` 与可见标记必须是布尔值。显式拒绝 bool 充当尺寸、计数或连续数值，避免 Python 将 `True` 当作 1。

~~~python
from math import isfinite, sqrt


def ceil_div(a, b):
    if (
        isinstance(a, bool)
        or not isinstance(a, int)
        or isinstance(b, bool)
        or not isinstance(b, int)
        or a <= 0
        or b <= 0
    ):
        raise ValueError("ceil_div inputs must be positive integers")
    return (a + b - 1) // b


def is_finite_real(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def dot(a, b):
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        raise ValueError("vectors must be lists or tuples")
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    if not all(is_finite_real(value) for value in (*a, *b)):
        raise ValueError("vectors must contain finite real numbers")
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    if not a:
        raise ValueError("vector must be non-empty")
    return sqrt(dot(a, a))


def cosine(a, b):
    denominator = norm(a) * norm(b)
    if denominator == 0.0:
        raise ValueError("cosine is undefined for a zero vector")
    return dot(a, b) / denominator


def mean(values):
    values = list(values)
    if not values:
        raise ValueError("mean requires at least one value")
    if not all(is_finite_real(value) for value in values):
        raise ValueError("mean values must be finite real numbers")
    return sum(values) / len(values)


def audit_video(config, frames):
    for field in (
        "batch",
        "channels",
        "frames",
        "height",
        "width",
        "spatial_patch",
        "temporal_patch",
        "temporal_scale",
        "spatial_scale",
        "latent_channels",
        "steps",
        "prompt_tokens",
        "token_budget",
    ):
        if (
            isinstance(config[field], bool)
            or not isinstance(config[field], int)
            or config[field] <= 0
        ):
            raise ValueError(f"{field} must be a positive integer")
    if not is_finite_real(config["guidance_scale"]):
        raise ValueError("guidance_scale must be a finite real number")
    if config["guidance_scale"] < 0.0:
        raise ValueError("guidance_scale must be non-negative")
    if not isinstance(config["use_cfg"], bool):
        raise ValueError("use_cfg must be boolean")
    if len(frames) < 3 or len(frames) > config["frames"]:
        raise ValueError("metric window must contain 3..config['frames'] frames")
    for frame in frames:
        if not is_finite_real(frame["center"]):
            raise ValueError("frame center must be a finite real number")
        if not isinstance(frame["identity"], (list, tuple)) or not frame["identity"]:
            raise ValueError("identity vector must be non-empty")
        if any(not is_finite_real(value) for value in frame["identity"]):
            raise ValueError("identity vector must contain finite real numbers")
        if not is_finite_real(frame["brightness"]):
            raise ValueError("brightness must be a finite real number")
        if not isinstance(frame["visible"], bool):
            raise ValueError("visible must be boolean")
    raw_shape = (
        config["batch"],
        config["channels"],
        config["frames"],
        config["height"],
        config["width"],
    )
    spatial_tokens_per_frame = (
        ceil_div(config["height"], config["spatial_patch"])
        * ceil_div(config["width"], config["spatial_patch"])
    )
    framewise_tokens = config["frames"] * spatial_tokens_per_frame
    st_grid = (
        ceil_div(config["frames"], config["temporal_patch"]),
        ceil_div(config["height"], config["spatial_patch"]),
        ceil_div(config["width"], config["spatial_patch"]),
    )
    st_tokens = st_grid[0] * st_grid[1] * st_grid[2]

    latent_shape = (
        config["batch"],
        config["latent_channels"],
        ceil_div(config["frames"], config["temporal_scale"]),
        ceil_div(config["height"], config["spatial_scale"]),
        ceil_div(config["width"], config["spatial_scale"]),
    )
    pixel_elements = 1
    for dimension in raw_shape:
        pixel_elements *= dimension
    latent_elements = 1
    for dimension in latent_shape:
        latent_elements *= dimension
    latent_tokens = latent_shape[2] * latent_shape[3] * latent_shape[4]

    cfg_branches = 2 if config["use_cfg"] else 1
    denoiser_sample_forward_equivalents = (
        config["batch"] * config["steps"] * cfg_branches
    )
    cross_attention_score_cells_one_head_layer = (
        config["steps"]
        * config["batch"]
        * latent_tokens
        * config["prompt_tokens"]
        * cfg_branches
    )

    centers = [item["center"] for item in frames]
    second_diffs = [
        centers[i + 1] - 2 * centers[i] + centers[i - 1]
        for i in range(1, len(centers) - 1)
    ]
    identity_cosines = [
        cosine(frames[i - 1]["identity"], frames[i]["identity"])
        for i in range(1, len(frames))
    ]
    brightness_diffs = [
        abs(frames[i]["brightness"] - frames[i - 1]["brightness"])
        for i in range(1, len(frames))
    ]
    object_visibility = mean(float(item["visible"]) for item in frames)

    observed_velocity = frames[1]["center"] - frames[0]["center"]
    rollout = [
        round(frames[0]["center"] + i * observed_velocity, 3)
        for i in range(len(frames))
    ]
    rollout_mae = mean(
        abs(predicted - observed)
        for predicted, observed in zip(rollout, centers)
    )

    report = {
        "raw_shape": raw_shape,
        "framewise_tokens": framewise_tokens,
        "spatiotemporal_grid": st_grid,
        "spatiotemporal_tokens": st_tokens,
        "token_ratio": round(st_tokens / framewise_tokens, 3),
        "latent_shape": latent_shape,
        "latent_element_ratio": round(latent_elements / pixel_elements, 6),
        "latent_tokens": latent_tokens,
        "cfg_branches": cfg_branches,
        "denoiser_sample_forward_equivalents": denoiser_sample_forward_equivalents,
        "cross_attention_score_cells_one_head_layer": cross_attention_score_cells_one_head_layer,
        "motion_second_difference": round(mean(abs(v) for v in second_diffs), 4),
        "minimum_identity_cosine": round(min(identity_cosines), 4),
        "average_brightness_change": round(mean(brightness_diffs), 4),
        "object_visibility": round(object_visibility, 3),
        "metric_window_frames": len(frames),
        "linear_rollout": rollout,
        "linear_rollout_mae": round(rollout_mae, 4),
    }
    checks = {
        "tokens_within_budget": st_tokens <= config["token_budget"],
        "latent_ratio_under_demo_limit": report["latent_element_ratio"] < 0.01,
        "cfg_forward_equivalents_match": denoiser_sample_forward_equivalents
        == config["batch"] * config["steps"] * cfg_branches,
        "metric_window_within_video": len(frames) <= config["frames"],
        "identity_above_demo_threshold": report["minimum_identity_cosine"] > 0.98,
        "brightness_change_under_demo_limit": report["average_brightness_change"] < 0.04,
        "motion_change_under_demo_limit": report["motion_second_difference"] < 0.03,
        "object_visible_in_demo": object_visibility == 1.0,
        "linear_rollout_error_under_demo_limit": report["linear_rollout_mae"] < 0.02,
    }
    report["checks"] = checks
    report["audit_consistent"] = all(checks.values())
    return report


config = {
    "batch": 1,
    "channels": 3,
    "frames": 16,
    "height": 256,
    "width": 256,
    "spatial_patch": 16,
    "temporal_patch": 2,
    "temporal_scale": 4,
    "spatial_scale": 8,
    "latent_channels": 4,
    "steps": 24,
    "guidance_scale": 6.0,
    "use_cfg": True,
    "prompt_tokens": 14,
    "token_budget": 4096,
}
frames = [
    {"center": 0.10, "identity": [1.00, 0.00], "brightness": 0.50, "visible": True},
    {"center": 0.21, "identity": [0.995, 0.05], "brightness": 0.52, "visible": True},
    {"center": 0.31, "identity": [0.990, 0.08], "brightness": 0.51, "visible": True},
    {"center": 0.43, "identity": [0.985, 0.10], "brightness": 0.53, "visible": True},
    {"center": 0.54, "identity": [0.980, 0.12], "brightness": 0.52, "visible": True},
]

report = audit_video(config, frames)
for key, value in report.items():
    print(f"{key}={value}")


def expects_value_error(function):
    try:
        function()
    except ValueError:
        return True
    return False


boundary_checks = {
    "zero_patch_rejected": expects_value_error(
        lambda: audit_video({**config, "spatial_patch": 0}, frames)
    ),
    "too_short_metric_window_rejected": expects_value_error(
        lambda: audit_video(config, [])
    ),
    "oversized_metric_window_rejected": expects_value_error(
        lambda: audit_video(
            {**config, "frames": 2},
            frames,
        )
    ),
    "zero_identity_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [
                {**frames[0], "identity": [0.0, 0.0]},
                frames[1],
                frames[2],
            ],
        )
    ),
    "mismatched_identity_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [
                {**frames[0], "identity": [1.0]},
                frames[1],
                frames[2],
            ],
        )
    ),
    "invalid_visibility_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [
                {**frames[0], "visible": 2.0},
                frames[1],
                frames[2],
            ],
        )
    ),
    "nonfinite_brightness_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [
                {**frames[0], "brightness": float("nan")},
                frames[1],
                frames[2],
            ],
        )
    ),
    "disabled_cfg_uses_one_branch": audit_video(
        {**config, "use_cfg": False, "guidance_scale": 1.0}, frames
    )["cfg_branches"] == 1,
    "disabled_cfg_forward_equivalents_match": audit_video(
        {**config, "use_cfg": False, "guidance_scale": 1.0}, frames
    )["denoiser_sample_forward_equivalents"]
    == config["batch"] * config["steps"],
    "boolean_count_rejected": expects_value_error(
        lambda: audit_video({**config, "frames": True}, frames)
    ),
    "boolean_guidance_rejected": expects_value_error(
        lambda: audit_video({**config, "guidance_scale": True}, frames)
    ),
    "boolean_center_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [{**frames[0], "center": True}, frames[1], frames[2]],
        )
    ),
    "boolean_identity_value_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [{**frames[0], "identity": [True, 0.0]}, frames[1], frames[2]],
        )
    ),
    "boolean_brightness_rejected": expects_value_error(
        lambda: audit_video(
            config,
            [{**frames[0], "brightness": True}, frames[1], frames[2]],
        )
    ),
}
assert all(report["checks"].values())
assert all(boundary_checks.values())
print(f"boundary_checks={boundary_checks}")
print(
    "all_checks_passed="
    f"{report['audit_consistent'] and all(boundary_checks.values())}"
)
~~~

运行这段代码得到的关键输出为：

~~~text
raw_shape=(1, 3, 16, 256, 256)
framewise_tokens=4096
spatiotemporal_grid=(8, 16, 16)
spatiotemporal_tokens=2048
token_ratio=0.5
latent_shape=(1, 4, 4, 32, 32)
latent_element_ratio=0.005208
latent_tokens=4096
cfg_branches=2
denoiser_sample_forward_equivalents=48
cross_attention_score_cells_one_head_layer=2752512
motion_second_difference=0.0133
minimum_identity_cosine=0.9987
average_brightness_change=0.015
object_visibility=1.0
metric_window_frames=5
linear_rollout=[0.1, 0.21, 0.32, 0.43, 0.54]
linear_rollout_mae=0.002
checks={'tokens_within_budget': True, 'latent_ratio_under_demo_limit': True, 'cfg_forward_equivalents_match': True, 'metric_window_within_video': True, 'identity_above_demo_threshold': True, 'brightness_change_under_demo_limit': True, 'motion_change_under_demo_limit': True, 'object_visible_in_demo': True, 'linear_rollout_error_under_demo_limit': True}
audit_consistent=True
boundary_checks={'zero_patch_rejected': True, 'too_short_metric_window_rejected': True, 'oversized_metric_window_rejected': True, 'zero_identity_rejected': True, 'mismatched_identity_rejected': True, 'invalid_visibility_rejected': True, 'nonfinite_brightness_rejected': True, 'disabled_cfg_uses_one_branch': True, 'disabled_cfg_forward_equivalents_match': True, 'boolean_count_rejected': True, 'boolean_guidance_rejected': True, 'boolean_center_rejected': True, 'boolean_identity_value_rejected': True, 'boolean_brightness_rejected': True}
all_checks_passed=True
~~~

这些数字能验证以下算术：

1. 逐帧切分得到 4096 个 token，时间 patch 为 2 时得到 2048 个 token。
2. 4 个 latent 通道、时间压缩 4、空间压缩 8 时，理想化元素比例为 0.005208。
3. batch=1、24 个采样步和 CFG 的两个条件分支，对应 48 个样本级 denoiser 前向等价量；实际框架调用数取决于是否拼接 batch。一个 attention 头、一层 cross-attention 的 score cell 数为 $24\times1\times4096\times14\times2=2,752,512$。
4. 人工轨迹的最小 identity cosine、亮度变化和二阶差分满足预先写明的教学阈值。
5. 线性 rollout 的 MAE 很小，只说明这组人工轨迹接近匀速运动，不说明任何真实模型已经学会世界动力学。

若把其中一帧的 visible 改为 False，或把某个 identity 向量改得差异很大，报告会指出对应的失败项。实际系统不应直接沿用这些阈值；阈值需要根据分辨率、主体类型、摄像机运动和任务损失从验证集估计。

## 8.21 从失败视频反推系统问题

### 8.21.1 先定位失败发生在哪一层

先把症状落到最早可能出错的一层，再决定要看哪份日志或做哪组对照：

| 看到的症状 | 先查哪里 | 能帮忙定位的证据 |
| --- | --- | --- |
| 杯子一开始就出现在错误位置 | 输入解码、时间戳、裁剪和条件预处理 | 可视化解码后帧与对齐后的动作条件 |
| 手臂或杯子细节在编码/重建后已消失 | tokenizer 或 VAE | 同一片段的输入与重建对照 |
| 动作条件在某一帧后突然错位 | 条件编码、时间戳基准和 padding mask | 逐帧打印条件索引和真实时间 |
| 短视频正常，长窗口开始漂移 | denoiser 的时间窗口和记忆机制 | 固定 prompt/seed，逐步增加时长并记录首个失败帧 |
| 每步画面异常或 CFG 后动作变僵 | scheduler、prediction type、CFG、精度 | 核对 checkpoint 配置并一次只切换一个参数 |
| 解码后、插帧后或拼接处才出现闪烁 | VAE decoder、超分辨率、插帧与窗口融合 | 保存每个阶段的中间输出并对齐时间戳 |
| 自动指标说闪烁但人工看是镜头运动，或相反 | 指标掩码、跟踪器和评估器 | 把背景、主体与全画面分开复核 |

这条路径比笼统地说“模型不够大”更有诊断价值。

### 8.21.2 用最小对照实验分离原因

可以设计下面几组对照：

- 固定 seed，只改变 temporal module，观察身份和运动是否变化；
- 固定模型，只改变 VAE，比较重建和生成质量；
- 固定 prompt，只改变视频长度，观察错误从哪一帧开始；
- 固定长度，只改变 fps，检查模型是否依赖固定时间尺度；
- 固定文本，只移除姿态或深度条件，测控制增益和副作用；
- 固定输出，只关掉 CFG，检查过强条件是否造成动作僵硬；
- 固定模型和输入，分别评估开放环与闭环 rollout。

每次只改变一个变量，才能把现象和原因联系起来。记录每个实验的模型版本、VAE、scheduler、采样步数、seed、硬件和后处理设置。

### 8.21.3 失败样本应按类型留存

建议给失败视频加结构化标签：flicker、identity_drift、motion_jump、geometry_error、occlusion_error、prompt_relation_error、physics_error、safety_error 和 audio_sync_error。标签不是模型能力本身，而是为了观察版本迭代后哪类错误减少、哪类错误被牺牲。

## 8.22 独立练习

建议把每题当成项目面试来回答：先说输入和验收目标，再走一遍数据或动作路径，最后给出一个可测结果和它的适用边界。

1. 一段 6 秒、30 fps、512 x 512 的视频使用 16 x 16 空间 patch，分别计算逐帧 token 数和时间 patch 为 2 时的 token 数，并说明这个数字如何影响显存估算。
2. 解释为什么时间 patch 减少 token 后，快速运动和小目标可能更难生成。
3. 给定 C_z=4、f_t=4、f_s=8，推导 latent 元素量相对于 RGB 视频的比例，并说明它不等于显存比例的原因。
4. 比较一次性全时空生成、关键帧加插帧和滑动窗口生成三种路线的长视频误差来源。
5. 为“一个红球被挡住后从桌子另一侧出现”设计身份保持、物体持久性和遮挡恢复三个指标。
6. 说明 brightness difference 为什么不能单独作为闪烁指标，并提出一个背景区域对照实验。
7. 设计一个能区分“主体移动”和“摄像机推进”的视频条件测试。
8. 写出一个动作条件 world model 的状态转移方程，并解释状态 s_t、动作 a_t、观察 o_t 的区别。
9. 说明一步预测准确为什么不代表多步闭环 rollout 准确，并设计一个开放环/闭环对照。
10. 比较像素重建、latent dynamics 和 JEPA 类预测型表征在任务相关信息、可解释性和生成画质方面的取舍。
11. 为“机器人把杯子推到桌边”设计一个反事实测试，至少改变两个环境或动作条件。
12. 解释 FVD 的均值和协方差分别比较什么，以及为什么报告 FVD 时必须记录特征提取器和预处理。
13. 用一个表格设计视频生成评估，至少包含画质、条件遵循、身份、运动、物理、安全和单位时长成本。
14. 运行本章 demo，将一帧的 identity、brightness 或 visible 改坏，说明报告中的哪些量发生变化。
15. 选择一个长视频失败案例，按“输入、压缩、条件、denoiser、采样、解码、评估”顺序提出最小对照实验。

## 8.23 本章小结

视频生成不是把图片重复播放，而是在空间信号之外建模时间、运动、身份和事件关系。以机器人推杯子为例，先确认输入帧、时间戳、动作和目标，再看表示与生成路径；帧数、分辨率和 fps 决定 token 与张量规模，时空 patch 和视频 latent 可以降低计算量，却可能损失细节、快速动作或短暂接触。

Video diffusion 在视频 latent 上进行加噪和去噪，级联模型、全时空模型、离散视频 token、自回归 Transformer 和 DiT 分别代表不同的状态空间与计算组织方式。文生视频适合表达高层意图，姿态、深度、光流、摄像机轨迹和音频等条件用于补充精细控制，但多条件也会带来时间对齐和冲突处理问题。

时序一致性必须拆成闪烁、身份、纹理、几何、运动和物体持久性来测；物理一致性还要进一步检查接触、碰撞、遮挡和反事实后果。FVD、视频文本相似度和 VBench 等工具各有覆盖范围，不能用一个总分替代任务型和人工评估。

World model 的核心是状态、观察、动作和状态转移。视频生成模型可能学到一些动态规律，但单段逼真视频不能证明模型会预测动作后果。要声称它支持控制，还要检查动作条件是否改变预测、误差如何随 rollout 累积、规划能否达成目标，以及闭环是否满足安全约束。

回答资深工程师的项目追问时，可以按这条顺序说：任务和输入是什么；模型输出经过哪些表示与计算；用哪些切片分别验收画质、条件、时间和物理后果；实际成本与失败率是多少；目前证据只支持生成、预测还是规划。这样既能解释机制，也不会把演示能力夸成未验证的系统能力。下一章将转向语音与音频生成，继续追踪连续信号如何被压缩、建模和接入多模态系统。

### 资料与阅读顺序

1. [Video Diffusion Models](https://arxiv.org/abs/2204.03458)：视频扩散、图像和视频联合训练、空间与时间延展。
2. [Imagen Video](https://arxiv.org/abs/2210.02303)：级联视频扩散、空间/时间超分辨率、v-parameterization 和 progressive distillation。
3. [Make-A-Video](https://arxiv.org/abs/2209.14792)：从文本-图像知识和无监督视频学习文生视频。
4. [Phenaki](https://arxiv.org/abs/2210.02399)：离散视频 token、变量长度和时间变化文本条件。
5. [Lumiere](https://arxiv.org/abs/2401.12945)：Space-Time U-Net 和整段时间生成的公开设计。
6. [VideoPoet](https://arxiv.org/abs/2312.14125)：多模态 decoder-only Transformer 的视频生成路线。
7. [CogVideoX](https://arxiv.org/abs/2408.06072)：3D VAE、Diffusion Transformer 和视频 token 压缩的公开案例。
8. [World Models](https://arxiv.org/abs/1803.10122)：压缩环境表示、动态模型与 imagined rollout 的早期工作。
9. [DreamerV3](https://arxiv.org/abs/2301.04104)：在学习到的世界模型中想象未来并改进策略。
10. [V-JEPA 2](https://arxiv.org/abs/2506.09985)：自监督视频表征、动作条件 latent world model 和规划实验。
11. [FVD v2](https://arxiv.org/abs/1812.01717v2)：视频生成的 Fréchet Video Distance 与评估挑战。
12. [VBench v1](https://arxiv.org/abs/2311.17982v1)：把视频生成质量拆成多个维度的 benchmark。
13. [Sora 2024 官方研究说明](https://openai.com/index/video-generation-models-as-world-simulators/)：公开的 patch 化视频表示和能力说明；未公开内容不应从页面之外推断。
14. [WBench](https://arxiv.org/abs/2605.25874v1)：多轮交互式视频 world model 评估；案例、交互类型和评分器均属于该论文协议。
15. [VBench-2.0](https://arxiv.org/abs/2503.21755v2)：内在忠实度的多维评估及自动评估器限制。
16. [PVBench](https://arxiv.org/abs/2610.26711v1)：对象级物理可测量性和视频生成物理合理性评估。
17. [World Models’ Last Exam in Physics](https://arxiv.org/abs/2610.08791v1)：受控物理现象任务，以及可观测性与物理量测量的区分。
18. [KeyFrame-Compass](https://arxiv.org/abs/2607.14202v1)：关键帧条件视频的执行质量评估，不代表一般 T2V 能力。

## 本章面试题

**Q1：视频为什么不是“图片列表”？时间维度改变了哪些任务/证据/失败？**
回答要点：视频增加了帧序/时间戳/帧率/时长/镜头/动作/因果/状态变化/音频同步，不只是多张独立图片；任务是文生视频/图生视频/编辑/预测/时序问答/动作条件/世界模型，输出要评空间质量、时间一致性、运动/物理、事件顺序、音频/字幕同步与安全。单帧漂亮可能动作跳变/身份漂移/顺序错/穿模/物体消失/违反物理；只抽关键帧可能漏关键动作/时间关系。需定义帧率/采样/时间区间/事件/证据/指标/预算，并在时间轴上对齐视频、音频、动作与文本条件。

**Q2：视频表示/时空 patch/token/延迟预算怎样计算？**
回答要点：原始视频 [T,H,W,C]/fps；按每秒帧/均匀或事件采样得到帧数，空间 patch（P×P）与时间 patch（P_t 帧）形成时空 token 数约 (T/P_t)×(H/P)×(W/P)，或 3D VAE/latent 压缩后时序长度×latent 空间 token；像素分辨率/帧率/时长/patch/压缩率/latent 通道共同决定 token、attention O(N²)、显存/KV、编码/解码/采样成本。长视频/高帧率/高分辨率成本增长快，常用时空 VAE/分块/滑窗/稀疏/层级/摘要/检索/抽帧降低；抽帧可能漏动作/时序/细节，要按任务/物理/身份/时间定位评估质量-预算曲线与回退（关键段高采样/分段/人工）。

**Q3：Video diffusion 怎样在时间维度上训练/生成？与图像 diffusion 的差别是什么？**
回答要点：图像 diffusion 在空间 latent/像素上加噪/去噪；视频 diffusion 在时空 latent/3D U-Net/时空 attention/时间卷积或 factorized spatial/temporal attention 上去噪，训练数据是视频-文本/时序片段，需建模帧间运动/时间一致/镜头/事件；条件可为文本/首帧/参考视频/音频/姿态/深度；时间维度增大模型/显存/计算/数据难度，长视频需分段/自回归/滑窗/状态/记忆/相机控制。评估不能只看单帧 FID，需时序一致性/运动/物理/身份/音频同步/事件/任务/人工；训练采样可能偏静态/重复/漂移/模式坍缩，需运动/多样性/长时/条件评估。

**Q4：文生视频、图生视频、编辑和条件控制（姿态/深度/相机/音频）各改变什么？**
回答要点：文生视频从文本/负提示生成整个时间序列，条件遵循/运动/剧情/镜头/一致性难；图生视频以参考图首帧/外观约束生成后续运动/场景，需保留身份/布局/风格同时生成合理动作，容易静态化/漂移/幻觉；视频编辑对已有视频改风格/对象/背景/动作需保留时空/身份/遮挡/时间一致性；条件控制（姿态/深度/相机/音频/轨迹）通过额外条件分支/控制信号/训练约束运动/构图/声画同步，但条件数据/估计误差/权重/强度/控制冲突影响质量。都要记录条件/参考/强度/种子/版本/预算，用条件遵循/时序/身份/物理/安全/人工评估及反事实/交换条件；更强控制可能牺牲自然性/多样性/成本。

**Q5：时序一致性要稳定什么、允许什么变化？指标与常见误区是什么？**
回答要点：要稳定身份/外观/物体数量/背景/空间布局/物理规则/谁在做什么/镜头/光照/风格（按任务），允许指定动作/表情/相机/场景变化/编辑；不应把“每帧相似度高”当一致，否则模型输出静止/冻结可能被奖励；常见失败：身份漂移/脸部抖动/物体消失/重复/瞬移/穿模/动作跳变/镜头跳/手脚错/物理违背/音画不同步。指标：相邻帧/长程身份相似度、光流/轨迹、关键点/物体跟踪、FVD/VBench 维度、事件/时序问答、人工/任务；需结合运动/变化/事件完成/遮挡/反事实/多长度，报告样本/切片/不确定性，不能只报一个一致性/流畅度分。

**Q6：World model 与视频生成有什么不同？状态、动作、rollout、物理和闭环验证是什么？**
回答要点：视频生成主要按文本/图像生成逼真片段；world model 强调内部状态/观测/动作转移预测（给定当前状态+动作预测未来观测/状态），可用于规划/控制/反事实/长程 rollout，需动作条件、状态一致性、可交互、闭环执行/与真实环境对照。相同视觉生成网络可被当作 world model 的一部分，但漂亮视频不证明状态转移/动作因果/物理/机器人可用；需动作条件数据、反事实/随机干预、多步/长时 rollout、执行一致性、真实/仿真对比、规划收益与安全。2026 物理/执行类基准（如 World Models' Last Exam in Physics 的 40 项受控物理任务/定量判据/8 模型 1280 视频、最佳 57.76/100；WorldOracle 类真机执行一致性）只支持其任务/模型/指标，不能推出通用物理理解/控制。

**Q7：视频生成评估、安全、版权、来源标注和成本有哪些特殊问题？**
回答要点：评估分帧质量/美学、时序一致性/运动、文本/图像/结构条件遵循、物理/因果、身份/一致性、音画同步、长视频/任务完成、人工/自动/安全/成本；FVD/VBench/FID/CLIP 只是特定分布/维度/特征代理，不保证单条视频事件/物理/身份正确。安全包含深度伪造/身份/未经授权肖像/声音、虚假信息、暴力/色情/仇恨、版权/商标/音乐、隐私/位置、prompt 注入/工具、模型滥用；来源/水印/C2PA/元数据可记录生成/编辑链但不证明真实/授权/版权，需同意/许可/审计/申诉/删除/人工。成本/能耗含数据/训练/采样步数/分辨率/帧数/显存/服务/存储/CDN/审核，按目标 workload 测延迟/吞吐/单位成功视频成本；对机器人/自动驾驶宣称需闭环/真实安全验证，不能用演示视频。

**Q8：一个视频生成/world model 案例出问题，怎样从失败视频反推系统？**
回答要点：固定提示/参考图/条件/模型/VAE/采样器/步数/CFG/seed/分辨率/帧率/时长/训练数据版本，沿链路查：文本/条件编码、帧采样/时空 token/位置/首帧/控制强度、VAE 重建/压缩、去噪/时间注意力/长时漂移、解码/插帧/后处理/音频/安全；按问题类型（静态/缺动作/身份漂移/跳变/物体消失/穿模/物理违背/音画错/条件不遵循/版权/注入）分层评估。做单变量反事实：换提示/参考图/条件/seed/步数/控制强度/帧率/长时，提供金标准状态/动作/物理判据/人工；区分模型能力/数据/条件/实现/采样/评估问题，给修复（数据/模型/控制/采样/长度/安全/回退）与回归，报告失败/成本/证据边界，不把单个好视频/一个指标当系统能力。
