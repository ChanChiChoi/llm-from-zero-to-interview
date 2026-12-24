# 第 17 章：Native INT4：原生量化权重为什么不等于部署时再量化

“这个模型是 INT4”是一句信息量很低的话。它可能只表示权重文件用 4 bit
保存，也可能表示权重经过 GPTQ 或 AWQ 等后训练量化，还可能表示模型发布方
已经为某种 GPU、某种 group size、某种 scale 布局和某个推理引擎准备了融合
kernel（针对特定硬件和张量布局优化的矩阵乘实现）。它们都可能被宣传为 4 bit
模型，但启动路径、显存账本、速度和质量并不相同。

本章把 native INT4 用作一个工程分类：量化后的 artifact（可部署模型产物）、
scale 和 metadata 布局、计算累加精度、目标硬件以及 runtime kernel 是协同设计
和发布的。这个称呼不是一个所有厂商都采用、字段完全统一的正式标准，所以
读者遇到模型卡中的 native、pre-quantized、W4A16、AWQ INT4 或 INT4 weight-only
时，仍然需要回到具体 manifest 和执行路径核对。

通用的量化对象、校准和质量框架见[第 7 章](07-量化与模型压缩.md)，推理引擎
和公开兼容性入口见[第 5 章](05-推理引擎.md)；FP4 权重格式见[第 15 章](15-fp4-mxfp4-nvfp4.md)，FP8 KV 状态见[第 16 章](16-fp8-kv-cache.md)。
本章沿 INT4 权重 artifact 的生成、读取和发布展开，不把这些对象合成一个“低精度开关”。

对初学者来说，可以把它想成把一套大型书籍压缩成小盒子：盒子占地变小，只
说明存储更省；如果阅读器每次都要先把整套书还原成原尺寸，阅读速度未必更快；
如果压缩时还改变了页码索引，引用和跳转也可能出错。对专家来说，需要同时
追踪 payload bit width、group axis、scale/zero-point、pack order、GEMM
kernel、累加 dtype、硬件 capability、并行切分和模型协议。

因此，部署 INT4 的问题不是“4 bit 能不能加载”，而是下面这条链是否闭合：

~~~text
高精度 checkpoint
  -> 量化方法与校准数据
  -> packed weight artifact
  -> scale / metadata layout
  -> native kernel 与累加路径
  -> runtime / hardware
  -> 质量、延迟、容量和回滚证据
~~~

## 17.1 先把“原生量化”说清楚

### 17.1.1 四个容易混在一起的概念

“4 bit”描述的是数值的存储位宽，却没有说明量化发生在什么时候、量化了
哪些张量以及计算时是否仍然使用高精度。至少要把下面四个概念分开：

| 概念 | 它真正描述的内容 | 它没有自动保证的事情 |
| --- | --- | --- |
| 4 bit payload | 某类张量的存储编码使用 4 bit | 不保证激活、KV 或累加也是 4 bit |
| PTQ artifact | 已有高精度模型经过校准或离线算法产生量化文件 | 不保证目标 runtime 有对应快路径 |
| QAT artifact | 训练过程让模型适应量化噪声 | 不保证文件布局和目标 kernel 已配套 |
| native execution path | runtime 用目标硬件支持的低比特 kernel 执行 | 不保证质量达到所有任务的高精度基线 |

PTQ 是 post-training quantization，通常先得到 BF16 或 FP16 checkpoint，再
用代表性数据估计 scale，或者用 GPTQ、AWQ 等方法优化权重。QAT 是
quantization-aware training，训练时让模型在前向过程中感受到近似的量化误差。
两者都可能产生高质量的 INT4 权重，但“native”在本章中强调的是 artifact
和执行系统的配套关系，不是训练方法的同义词。

### 17.1.2 小白视角：为什么文件能打开仍然不够

加载器能读出张量，只能证明文件的字节布局至少满足加载器的最低要求。后面
还会发生三件事：

1. runtime 要根据 scale 把 packed value 解释成近似权重；
2. kernel 要把这种布局送入矩阵乘，并用正确 dtype 累加；
3. 模型协议要和这个权重版本的 config、tokenizer、template 以及 adapter
   保持一致。

任何一步错了，结果都可能是“程序没有报错，但答案悄悄变差”。例如 group
size（每组共用一个缩放值的权重数量）读错时，张量 shape 仍然正确，输出却会
持续偏离；kernel 不支持某个矩阵形状时，服务也许只是慢很多。

### 17.1.3 专家视角：native 是一组联合版本

部署交接时，先拿一条真实 manifest 核对：权重来自哪个 checkpoint、用什么
方法量化、每组 scale 怎么存、哪些层保留高精度、目标 GPU 和 runtime 会选哪个
kernel。字段缺失时，模型可能照样加载，却无法解释质量或性能差异。

可以把联合契约记成：

~~~text
artifact = packed weights + scales/layout
          + accumulation dtype + kernel
          + hardware/runtime + model protocol
~~~

例如，只升级 engine 时，权重文件没有变，但 kernel 选择或 layout 转换可能变化；如果 chat template 同时变了，线上答案变化也不能全部归因于 INT4。面试时可以按“模型版本—量化产物—运行时路径—任务验收”逐项说明，而不只报一个 4 bit 标签。

## 17.2 为什么先量化权重，以及显存账本如何计算

### 17.2.1 权重是固定成本，KV 是动态成本

启动 worker 时，模型权重通常一次性常驻显存；请求到来后，KV Cache 会随活跃请求和上下文长度增长，workspace、通信 buffer 和 allocator 余量则受 batch、并行方式及 kernel 影响。先分清这几类空间，才能判断 INT4 释放的显存会用在哪里。

一个 worker 的峰值账本至少包括：

- 常驻权重：INT4 payload、scale、metadata，以及保留高精度的模块；
- 请求状态：KV Cache 和随请求增长的临时空间；
- 执行开销：GEMM、attention、编译 kernel 的 workspace；
- 系统开销：通信 buffer、框架常驻空间和 allocator 碎片；
- 策略余量：为长度尖峰、OOM 重试和滚动发布预留的空间。

把实测峰值记成这些项目之和，预算余量另列，团队就能看出“模型装不下”究竟卡在权重还是长上下文 KV。下面用统一数字把这本账算一遍。

### 17.2.2 一个实际的数量级例子

假设 BF16 权重占 400 GiB。仅从 payload 看，INT4 约占：

~~~math
M_{\mathrm{INT4,payload}}
=
400\times\frac{4}{16}
=
100\ \mathrm{GiB}
~~~

如果 scale、zero point、对齐和未量化层共同占 15 GiB，INT4 权重相关空间
就是 115 GiB，而不是 100 GiB。假设另有 20 GiB KV、16 GiB workspace、
8 GiB 通信 buffer 和 6 GiB runtime 常驻空间，则两个版本的粗略账本为：

| 项目 | BF16 权重 | INT4 权重 |
| --- | ---: | ---: |
| 权重相关 | 400 GiB | 115 GiB |
| KV Cache | 20 GiB | 20 GiB |
| workspace | 16 GiB | 16 GiB |
| 通信 buffer | 8 GiB | 8 GiB |
| runtime 常驻 | 6 GiB | 6 GiB |
| 合计 | 450 GiB | 165 GiB |

这个例子说明，INT4 确实可能显著改变模型并行规模，但它没有把 KV、workspace
和通信 buffer 一起变成四分之一。若长上下文使 KV 从 20 GiB 增加到 100 GiB，
系统瓶颈就可能再次转移到 KV。

### 17.2.3 GPU 数量也不是简单除法

上一小节的 BF16 worker 总账是 450 GiB。若每张卡是 80 GiB、只给 worker 使用 85%，可用空间就是 68 GiB；450/68 向上取整为 7 张，这是单纯按容量算出的下界。若 runtime 的 tensor parallel 只允许 4 路或 8 路，实际方案可能要取 8 张；节点拓扑、通信带宽和备用副本还会继续影响部署数。

一般的容量下界可以写成：

~~~math
N_{\mathrm{raw}}=\left\lceil\frac{M_{\mathrm{peak}}}{uC_{\mathrm{gpu}}}\right\rceil
~~~

$u$ 是单卡可用比例，$C_{\mathrm{gpu}}$ 是单卡显存。若已把明确的 reserve 加进总预算，就直接用预算除以卡容量，不要再乘一次可用比例，否则会重复计算余量。这个下界只回答“显存能不能放下”，不代表 runtime 一定支持该并行度。

### 17.2.4 小白视角：为什么显存省了，速度可能没有翻倍

如果程序先读取 INT4，再把每个权重恢复成 BF16，矩阵乘仍然用 BF16，那么
计算器看到的仍是高精度矩阵。此时得到的主要是存储收益；解包还可能增加
额外工作。

如果 GPU 有支持这种 pack layout 的融合 kernel，权重可以在更接近矩阵乘的
位置解包，减少显存带宽压力，才有机会改善速度。但实际 decode 可能由 KV
读取、调度或网络通信限制，所以“权重缩小四倍”和“请求吞吐提高四倍”之间
没有直接推导关系。

## 17.3 INT4 的量化数学：scale、zero point 与分组

### 17.3.1 对称量化

先看一次手算。某组权重是 [-0.9, -0.2, 0.3, 1.1]，量化器使用 [-7, 7] 这 15 个对称整数码。让最大绝对值 1.1 对应 7，则 scale 约为 1.1/7=0.157。原值 0.3 除以 scale 约为 1.91，舍入后存成整数 2；读取时再乘回 scale，得到约 0.314。权重没有原样保存，但误差只有约 0.014。

一般过程可以写成：

~~~math
s=\frac{\max_i |w_i|}{q_{\max}},
\qquad
q_i=\mathrm{clip}\left(\mathrm{round}(w_i/s),q_{\min},q_{\max}\right),
\qquad
\hat{w}_i=sq_i
~~~

$q_i$ 是存下来的整数码，$s$ 是 scale，$\hat{w}_i$ 是运行时还原的近似权重。有符号 4-bit 编码可表示 [-8,7]；为了让正负码本对称，量化器常用 [-7,7] 并空出 -8。文件声明的是编码位宽，具体码本仍要读量化配置。

如果同一组里有一个很大的异常值，scale 会被它拉大，普通权重可用的刻度就更粗；裁剪能给普通值更细的刻度，却会让被裁剪的大值产生饱和误差。实际选择要看目标任务的误差，而不是只看公式。

### 17.3.2 非对称量化

假设一个 group 的权重大多为正，例如 [0.6, 0.8, 1.0, 1.2]。如果码本强行围绕零点对称，负值一侧的整数码基本用不上；非对称量化可以把可用整数范围铺到这个 group 的实际最小值和最大值之间，但要额外保存零点。

~~~math
q_i=\mathrm{clip}\left(\mathrm{round}(w_i/s)+z,q_{\min},q_{\max}\right),
\qquad
\hat{w}_i=s(q_i-z)
~~~

$s$ 决定相邻码点间距，$z$ 让整数码整体平移。这样可能更贴合偏斜分布，也增加了 metadata 和 kernel 处理；某个 artifact 是否使用对称或非对称码本，不能由“INT4”三个字符推断。

### 17.3.3 group size 是精度和开销的旋钮

可以把 group size 想成“一把 scale 要管多少个权重”。同样是 256 个 INT4 权重，payload 固定为 128 bytes。若 scale 用 FP16，group size=128 时要存 2 个 scale，总计 132 bytes；group size=64 时要存 4 个 scale，总计 136 bytes。更小的 group 多花了 4 bytes，但能让 scale 更贴近局部权重分布。

这只是存储账，不足以断言哪种设置质量更好或速度更快。小 group 通常需要更多 scale 读取和索引，也可能更细致地适配局部权重；最终要测目标任务，并确认目标 kernel 支持该分组。

一般地，若每组有 G 个权重，scale、zero point 和其他 metadata 分别占 $b_s$、$b_z$、$b_m$ bytes，则：

~~~math
B_{\mathrm{group}}\approx 0.5G+b_s+b_z+b_m,
\qquad
b_{\mathrm{param}}\approx 0.5+\frac{b_s+b_z+b_m}{G}
~~~

这里的 0.5 是每个 INT4 权重的 payload bytes，不含对齐、未量化模块和格式特有信息。常见的 32、64、128 等取值是候选配置，不是跨模型通用的质量结论。

### 17.3.4 pack layout 也是格式的一部分

两个文件都可以把数值称为 INT4，但它们可能在一个 byte 的高低 nibble 顺序、
矩阵转置、group axis、scale 顺序、padding 和 shard 边界上不同。loader 如果
把高 nibble 当低 nibble，数值仍然落在合法的 4 bit 范围，模型却会得到几乎
不可解释的输出。

因此 manifest 不能只写 dtype=int4。至少要同时描述：

~~~text
signed_or_unsigned
pack_order
group_axis
group_size
scale_axis
scale_dtype
zero_point_dtype
padding_rule
shard_boundary
~~~

## 17.4 PTQ、QAT 和 native artifact 的关系

### 17.4.1 PTQ：先有模型，再适配量化

PTQ 的典型链路是：

1. 读取 BF16/FP16 checkpoint；
2. 用代表性样本运行校准，观察权重或激活分布；
3. 确定 scale、group size、保留高精度模块和量化对象；
4. 生成 packed artifact；
5. 用目标 runtime 做质量和性能回归。

它的优势是灵活。同一个高精度 checkpoint 可以为不同 GPU、不同 group size 或
不同 workload 生成多个版本。它的风险是校准数据、量化算法和目标 kernel
之间可能不匹配。

### 17.4.2 GPTQ：用误差传播考虑权重重要性

部署工程师先会看到一个现象：直接把每个权重舍入到最近的 INT4 刻度（RTN），单个权重的误差看起来不大，层输出却可能变得明显。原因是某些输入通道经常一起出现，第一处量化误差会沿着这组相关通道影响输出。

用一个两通道教学例子看补偿过程。校准数据表明两路输入相关，第一路权重从 0.62 舍入到 0.42，产生 0.20 的误差。只做 RTN 时，第二路权重 0.50 完全不动；GPTQ 利用校准输入中通道间的关系，把一部分误差分给第二路，示意更新到 0.34。这样做的目标是让这批校准输入上的层输出尽量接近原模型，而不是保证每个线上样本都不变。

这个局部目标可以写为：

~~~math
\mathcal{L}(W_q)=\left\|(W-W_q)X\right\|_F^2,
\qquad
H\approx 2XX^\top+\lambda I
~~~

$X$ 是校准时收集的输入激活；$H$ 概括这些输入通道的相关性，常被称为局部重建目标的近似 Hessian；$\lambda I$ 是阻尼项，用来改善数值稳定性。上面的数字例子对应一种非零通道关联，真正的补偿由算法根据数据计算，不是人工固定为 0.16。

工程上可以把 GPTQ 看成三个动作：收集代表性输入、估计哪些权重误差会影响层输出、量化一个部分后再调整剩余权重。论文实现还用分块处理来控制计算量；实际是否值得用它，要看校准耗时、目标切片质量和运行时 kernel。GPTQ 是权重生成算法，名称本身不说明 serving kernel，也不会自动减少矩阵乘的乘加次数。

原论文的 WikiText-2 实验中，OPT-175B 的 4-bit GPTQ 困惑度接近 FP16，明显优于同设定 RTN；这个结果绑定论文的模型、校准数据和评测集。它支持“利用校准输入补偿舍入误差可能有帮助”，不能替代代码、工具、数字和长上下文任务回归。

### 17.4.3 AWQ：激活感知的等价通道缩放

设两个输入通道的平均激活幅度分别是 4 和 1。若第一路总是比第二路大，它对应权重的微小误差更容易传到层输出。AWQ 会用校准样本找出这类敏感通道，再对它做成对缩放：把权重放大一些，同时把输入缩小相同比例，浮点计算的结果保持不变。

对线性层 $Y=XW$，若 $D_s$ 是通道缩放矩阵，量化前有：

~~~math
XW=(XD_s^{-1})(D_sW)
~~~

接下来量化 $D_sW$。由于敏感通道的权重在量化前被放大，它们相对于同一组的刻度更容易获得有效表示；量化后输入缩放与权重缩放不再完美抵消，残余误差要在校准集上评测。论文方法会搜索缩放强度并可配合 clipping，不能把某个固定缩放比例套到所有模型。

AWQ 主要是量化权重的 PTQ 方法，不等于“保留少数权重为 FP16”。它与 GPTQ 的侧重点不同：GPTQ 直接补偿量化误差，AWQ 先利用激活幅度调整通道尺度。二者都依赖目标域校准，也都需要单独核对 artifact 布局和推理后端。

原论文在特定 OPT、INT3 和 WikiText-2 条件下报告 AWQ 优于 RTN；这是算法研究证据，不是业务任务保证。部署时仍应使用代码、数字、JSON、长上下文和工具调用的目标切片来做选择。

### 17.4.4 QAT：让模型在训练时适应噪声

PTQ 是拿现成模型做转换；QAT 会让模型在训练过程中反复“看到”量化带来的变化。比如原权重 0.33 在一次量化—反量化后近似成 0.29，QAT 的前向计算用这个近似值，训练再调整高精度副本，让模型逐渐适应这类误差。

一类 fake-quant 前向可写成：

~~~math
W_{\mathrm{fake}}
=
s\cdot\mathrm{clip}
\left(
\mathrm{round}\left(\frac{W}{s}\right),q_{\min},q_{\max}
\right)
~~~

round 不可微，训练框架会用替代梯度等方法让参数仍能更新。QAT 可以减少部分量化退化，但代价是训练数据、训练周期和重新验收；“做过 QAT”也不说明导出后就是目标 runtime 支持的格式。

例如 LLM-QAT 研究让原模型生成训练文本并提供 logits 作为软标签，还联合研究权重、激活和 KV 的量化训练。它展示了一种额外训练路线，不等于所有部署团队都需要训练 QAT，也不保证任意 serving kernel 兼容。

### 17.4.5 代表方案解决的是不同层的问题

选型时先问当前卡在哪一层：质量不达标、artifact 难转换，还是推理时没有快 kernel？这些方案解决的问题不同。

| 名称 | 它解决什么 | 工程师应检查什么 |
| --- | --- | --- |
| RTN | 最简单的逐权重舍入基线 | 目标任务退化是否已经超过门槛 |
| GPTQ | 利用校准输入补偿权重量化误差 | 校准集是否覆盖业务输入，量化质量是否值得额外转换成本 |
| AWQ | 利用激活幅度调整敏感通道的表示 | 通道统计、scale 搜索和目标 backend 是否匹配 |
| MARLIN | 为兼容的 W4A16 权重提供高效执行 kernel | GPU、batch、矩阵形状和 pack/group 布局是否命中该 kernel |

GPTQ/AWQ 是权重怎样生成的问题，MARLIN 是权重怎样执行的问题。一个项目可以先用 AWQ 生成权重，再在支持的 GPU/runtime 上使用相应 kernel；二者的质量贡献和速度贡献要分开测。

对比不同论文或博客中的速度数字前，先确认模型、GPU、batch、输入输出长度、kernel 和 baseline 是否一致。[PyTorch 团队的 Llama 3.1 8B/H100 示例](https://pytorch.org/blog/accelerating-llm-inference/)显示，INT4 weight-only 相对其 BF16 基线在 batch 1 decode 约 1.95 倍，在 batch 32 约 1.16 倍；这说明同一方案也会随负载变化，不能当作你的服务承诺。目标环境的压测才是容量和性能结论。

## 17.5 Native INT4 artifact 是一份联合契约

### 17.5.1 manifest 应该记录什么

一个可以交给部署团队的量化 artifact，至少要有类似下面的元数据。示例字段
是工程建议，不代表所有 runtime 使用相同的名称：

~~~text
base_model_revision
quant_method
weight_dtype
activation_dtype
accumulate_dtype
group_size
group_axis
scale_dtype
zero_point_dtype
pack_order
weight_layout
excluded_modules
calibration_revision
target_gpu_arch
kernel_revision
engine_revision
tensor_parallel_degree
tokenizer_revision
chat_template_hash
adapter_revision
weight_artifact_schema_version
kv_cache_schema_version
known_fallbacks
~~~

base_model_revision 防止把同名但不同权重的模型混用；quant_method 说明是
GPTQ、AWQ、普通 round-to-nearest 还是其他算法；excluded_modules 说明哪些
层保留高精度；target_gpu_arch、kernel_revision 和 engine_revision 决定
能否走预期执行路径。

tokenizer_revision 和 chat_template_hash 也不能省略。量化误差之外，模板
变化可能改变输入边界、工具 schema 和生成格式，导致一次错误被误归因于 INT4。

### 17.5.2 血缘链比文件后缀更重要

量化版本应能沿着下面的链回溯：

~~~text
base checkpoint
  -> calibration set and method
  -> quantized artifact
  -> pack / scale conversion
  -> kernel and engine build
  -> golden evaluation
  -> deployment release
~~~

如果只保存最后一个 .safetensors 或某个引擎二进制，线上质量下降时就无法
判断是校准分布问题、pack 顺序问题、kernel 回退还是模板变化。artifact checksum、
转换脚本版本和评测数据 revision 应该和权重一起进入发布存储。

### 17.5.3 加载成功不等于语义兼容

可以把兼容性分成三道检查：

1. **文件能读**：shape、dtype 和文件结构能否被 loader 接受；
2. **数值解释正确**：scale、zero point、group 轴和 packed 编码是否按同一约定还原；
3. **任务结果可用**：代码、数字、引用、工具调用和安全行为是否达到要求。

例如，同一组 256 个权重，group size=64 需要 4 个 scale，group size=128 只需要 2 个。权重 shape 可以相同，但 scale 覆盖的权重范围不同；如果 runtime 用错 group size，文件有机会成功加载，数值却会错位。manifest 必须记录 group size、group axis、scale dtype 和布局 schema，并通过固定输入的 logits/结构化输出检查。

scale 分组正确也不代表 packed byte 顺序正确。manifest 还要说明 nibble 顺序、矩阵转置、padding 和 shard 边界；这些字段定义了量化权重与 kernel 间的 ABI。下一节讲执行路径，17.7.4 再用并行切分说明为什么布局字段必须锁定。

## 17.6 从 packed weight 到矩阵乘：执行路径的差异

### 17.6.1 路径 A：先解包，再用高精度 GEMM

先看运行时实际做了什么：

~~~text
packed INT4 weight
  -> unpack integer values
  -> apply scale / zero point
  -> build BF16 or FP16 weight
  -> run ordinary high-precision GEMM
~~~

这种路径容易复用成熟的高精度矩阵乘，常用于兼容性优先或尚无专用 kernel 的模块。代价是要分配临时空间、读取和转换权重；磁盘文件更小不代表每个 token 都少搬运权重，也不保证速度变快。定位性能时要在 profiler 里看反量化和 GEMM 各自耗时。

### 17.6.2 路径 B：融合的 W4A16

W4A16 表示权重用 4 bit 存储、激活用 16 bit 参与计算。融合 kernel 可以在矩阵乘过程中读取 packed 权重和 scale，边解码边计算，避免先生成一整份 BF16 权重：

~~~math
Y\approx\mathrm{GEMM}\left(X_{\mathrm{BF16/FP16}},D(Q(W_{\mathrm{INT4}}),S)\right)_{\mathrm{acc}}
~~~

这里 $Q(W)$ 是压缩权重，$D$ 按 scale 和 zero point 解码，acc 表示累加精度。它仍然不是 W4A4：激活没有因此变成 4 bit，累加也可能使用更高精度。

[TensorRT-LLM 1.2.0 量化文档](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/quantization.html)列出 GPTQ/AWQ 的 W4A16/W4A8 路径及相关量化入口。具体模型、GPU、shape 和 engine 配置是否走融合路径，必须检查目标版本的支持信息和启动/profiler 日志；标签本身不能证明 kernel 命中。

### 17.6.3 W4A8 和更低精度激活

如果激活也量化到 8 bit，常写作 W4A8。它减少激活带宽，但要额外处理激活
scale、动态范围和更低精度的矩阵乘。激活通常随 batch、输入内容和层变化，
校准和运行时统计比静态权重量化更复杂。

看到“INT4 inference”时，要先问它是 W4A16、W4A8，还是只把权重存储为
INT4 后在计算前恢复。权重 bit width、激活 bit width、KV dtype 和累加 dtype
必须分开报告。

### 17.6.4 kernel 覆盖决定真实收益

同一个 engine 可能为常见矩阵形状提供 fused INT4 kernel，却在以下情况回退：

- group size 不在支持集合；
- hidden size 或 output size 不能满足 tile 对齐；
- tensor parallel 切分后局部矩阵形状不合适；
- 某个模块没有对应的量化实现；
- GPU compute capability 不满足要求；
- scale dtype、pack order 或 activation dtype 不匹配。

不同 runtime 的回退行为不同。以 vLLM 当前 kernel 文档为例，backend 是否有 WNA16 类型并不代表目标 GPU、矩阵 shape 和 scale layout 一定可用；auto 模式会选择能实现该层的 kernel，多数量化类型会在启动日志里记录实际 kernel，日志才是部署的核对依据。显式指定的 backend 若没有该量化类型的 kernel，会给出警告并回到自动选择；若有该类型 kernel、但它不能处理当前设备或层，启动会失败。因此要把“自动改选”“高精度 fallback”和“启动失败”分开记账。
生产 trace 还应记录量化模块覆盖率、dequant 时间和 fallback 原因，不能只记录配置文件中的 int4。

## 17.7 group size、scale 布局与并行切分

### 17.7.1 scale 存储也有成本

128 个权重各占 4 bit，payload 是 64 bytes；若这一组另存一个 2-byte scale，总计 66 bytes，平均每个权重约 0.516 byte。BF16 每个权重是 2 bytes，所以示例约为原权重存储的 25.8%，还没计入 zero point、对齐和未量化模块。

可以用下面的近似式把具体配置换算成自己的 manifest：

~~~math
b_{\mathrm{avg}}\approx 0.5+\frac{b_s+b_z+b_m}{G}
~~~

其中 G 是 group size，$b_s$、$b_z$、$b_m$ 分别是每组 scale、zero point 和其他 metadata 的 bytes。实际占用仍以序列化文件和 runtime 常驻量为准。

### 17.7.2 tensor parallel 的边界

假设 group size 是 128，而 tensor parallel 把某个量化轴切成每卡 96 个权重：切分点落在 group 中间，scale 就会跨卡解释数据。工程实现必须明确是调整 shard 边界、复制 scale、重新分组，还是拒绝这组并行配置。若每卡分到 256 个权重，group 边界则可以对齐。

在 group 轴确实被切分时，下面是一个有用的必要条件：

~~~math
\mathrm{shard\_size}\bmod G=0
~~~

它不保证所有 kernel 都兼容；tile、padding、矩阵转置和 scale 连续性还要另查。最终应看目标 runtime 对实际 shard shape 的启动结果和所选 kernel。

### 17.7.3 pipeline parallel 和混合精度模块

pipeline parallel 按层切分，某一阶段可能包含保留高精度的 embedding、norm、
projector 或 output head。每个 stage 的量化配置不能假定相同；发布 manifest
应记录 module-level map，而不是只放一个全局 dtype。

跨 stage 的 hidden state 通常仍要使用约定的 activation dtype。若一边把
activation 当 BF16，另一边按 FP8 scale 解码，模型可能在通信层面成功运行，
却产生难以定位的数值漂移。

### 17.7.4 pack 顺序和 ABI

pack order、字节端序、矩阵转置、scale 索引顺序、padding 和 shard 边界共同构成量化 kernel 的 ABI。更换 engine 或转换器时，即使模型和 group size 不变，也可能需要重新打包；因此 manifest 应同时记录 artifact schema 和转换器版本。

用 8 个权重、group size=4 做一个切分检查：若 tensor parallel 在第 4 个权重处分片，两组可以各自留在一张卡；若在第 2 个权重处分片，第一组跨越两张卡，运行时就必须按 ABI 规定复制 scale、重新分组或拒绝该布局。仅凭分片后的 shape 能对上，不能判断结果正确。

生产核对时，用目标 runtime 启动一次并查看所选 kernel、量化模块覆盖率和 fallback 原因。前文的数值打包示例已经说明 nibble 顺序的风险，这里不再重复手算 byte 编码。

## 17.8 校准数据决定量化误差落在哪里

### 17.8.1 校准集不是越大越好，而是要覆盖真实路径

校准集的作用不是让报告看起来有一个更大的样本数，而是让 scale 和误差补偿
看到未来会出现的激活分布。至少应分桶覆盖：

| 数据桶 | 需要观察的风险 |
| --- | --- |
| 中文、英文和低资源语言 | token 频率与隐藏状态分布不同 |
| 代码和配置文件 | 符号、缩进、长标识符和精确复制 |
| 数字、表格和金融字段 | 小数位、单位、排序和引用 |
| 长上下文 RAG | 远距离 evidence 与中间位置 |
| 工具 JSON | schema、枚举、参数边界和停止条件 |
| 多模态 placeholder | 图像、音频、视频 token 后的连接层 |
| 拒答和安全样本 | 安全边界及误拒答风险 |

如果校准集只有短英文聊天，不能据此断言代码、长文档和工具调用安全。
校准样本还要固定 tokenizer、template 和输入长度分布，否则量化实验与部署
请求并不是同一个输入协议。

### 17.8.2 层敏感性实验

假设一组代码测试在全 INT4 时通过 90%，只把第 23 层恢复为 BF16 后通过 94%。这提示第 23 层值得进一步检查，但还不能说明它对其他任务或其他模型同样敏感。每次只改变一个因素，用相同请求重跑，才能把质量变化归因到层恢复。

比较方式可以写成：

~~~math
\Delta_l=Q_{\mathrm{mixed},l}-Q_{\mathrm{INT4}}
~~~

这里两项都应使用同一任务切片和相同请求；准确率越高越好，错误率/PPL 越低越好，方向要先统一。若一次恢复多层、同时换了校准数据和 kernel，差值就无法说明是哪项改变起作用。

多个任务桶可按业务比例计算总体趋势，但不能让普通聊天高分抵消安全、财务数字或工具副作用这类硬门槛。汇总值用于观察，关键风险切片仍应单独过线。

### 17.8.3 哪些模块可能需要保留高精度

很多模型的 embedding、归一化、attention projection、MoE router、跨模态
projector、lm head 或长上下文路径可能对量化更敏感，但这不是固定规则。
判断依据应该来自层消融、校准数据和目标任务，而不是照抄另一个模型的配置。

混合精度配置可能是 INT4 权重、FP8 激活、BF16 累加，并对少数层保留 BF16
权重。它通常能在质量和容量之间取得更平衡，但也增加 manifest、kernel 覆盖、
测试矩阵和运维复杂度。

## 17.9 质量评估：不要只看 perplexity

### 17.9.1 高精度基线和候选路径必须使用同一请求

比较 BF16 和 INT4 时，先固定模型 revision、tokenizer、chat template、随机种子、采样参数、stop 条件和最大输出长度；否则差异可能来自请求协议，而不是量化。

还可以看一个位置上的 token 排名。假设 BF16 给“,” 的概率是 0.51、给“}”是 0.49；INT4 后变成 0.49 和 0.51。两个分布很接近，下一 token 却反转了，结构化输出可能因此从合法 JSON 变成非法 JSON。数值误差有助于定位，最终是否可用仍要看真实任务验收。

对同一位置的基线分布 p 和候选分布 q，可用 KL 散度描述整体变化：

~~~math
D_{\mathrm{KL}}(p\parallel q)=\sum_v p(v)\log\frac{p(v)}{q(v)}
~~~

$v$ 遍历词表。固定前缀 logits 和 KL 适合排查数值变化，但不能替代代码测试、schema 合法率或端到端成功率。

### 17.9.2 任务切片和指标分母

| 任务 | 更应该观察的指标 |
| --- | --- |
| 普通聊天 | helpfulness、拒答率、长度和延迟 |
| 代码生成 | 测试通过率、编译率、补丁正确率 |
| 数字问答 | exact match、数字复制和单位正确率 |
| RAG | evidence recall、citation support、unsupported claim |
| 工具调用 | schema 合法率、参数准确率、重复提交率 |
| 结构化输出 | JSON/schema 合法率和字段级正确率 |
| 安全任务 | unsafe completion、误拒答和攻击成功率 |
| 长上下文 | 远距离检索、位置分桶和多轮状态保持 |

每个指标都要写清分母。例如 JSON 合法率是“可解析响应数 / 需要 JSON 的响应
数”，工具参数准确率不能把没有发起工具调用的普通聊天混进分母。量化后
如果模型更早停止，平均输出长度变短不能直接当成性能提升。

聚合结果还会被样本比例掩盖。假设离线集有 1,000 个工具型代码修改请求，其中
900 个低风险任务和 100 个高风险任务；两组使用同一个验收事件：补丁编译通过、
测试通过、工具参数与预期一致且没有重复副作用。候选模型在低风险组成功率为
0.99，在高风险组为 0.70，则成功数分别是 $900\times 0.99=891$ 和 $100\times 0.70=70$，
全体为 $961/1000=0.961$。若只看 0.95 的总体门槛，它会通过；但高风险切片
只有 0.70，远低于同一门槛。发布决策因此要同时要求总体门槛与每个预先定义的
高风险切片门槛。这里可以合并，是因为两组采用同一个二元端到端验收事件；如果
一个桶报告编译率、另一个桶报告主观帮助度，就必须分别呈现，不能把不同指标
拼成一个加权分数。

### 17.9.3 质量失败和 fallback 要分开

一条请求失败可能来自五个不同地方：

1. INT4 数值误差；
2. kernel 回退导致超时；
3. schema 或 tokenizer/template 不兼容；
4. 资源不足造成取消或重试；
5. 外部工具或检索系统失败。

日志需要把这些原因分开，否则一个总成功率无法回答“量化是否值得”。对于
能够回退到 BF16 的请求，还要记录回退前后使用的权重版本、kernel、显存峰值
和最终任务结果。

### 17.9.4 单位成功任务成本

先用一批原始请求算一遍：处理 100 条请求共花 120 个成本单位，重试、fallback、验证和人工复核都已算在内；最终 90 条完成任务验收。单位成功成本就是 120/90≈1.33。

一般写成：

~~~math
C_{\mathrm{success}}
=
\frac{\mathbb{E}[C_{\mathrm{all\ per\ original\ request}}]}{p_{\mathrm{final}}}
~~~

成本和成功率必须来自同一批原始请求；不能把“成功尝试数/所有尝试数”当作原始请求成功率，也不能把已计入总账的重试再加一次。INT4 即使省了 GPU，如果 JSON 失败导致重试或代码需要人工修复，单位成功成本仍可能上升。

## 17.10 INT4 对容量、并发和延迟的真实影响

### 17.10.1 并发由多个约束共同决定

假设一个 worker 可用显存是 68 GiB，权重占 40 GiB，runtime 和固定 workspace 占 10 GiB。每个活跃请求平均再占 2 GiB（例如 1.5 GiB KV 加 0.5 GiB 增量 workspace），还剩 18 GiB，显存给出的上限是 9 个活跃请求。权重降到 15 GiB 后，按同一假设可容纳 21 个；如果 scheduler 上限是 16，最终仍不超过 16。

一般可以把这些限制写成：

~~~math
N_{\mathrm{active}}
\le
\min\left(
\max\left(0,\left\lfloor
\frac{B_{\mathrm{worker}}-M_{\mathrm{weight}}-M_{\mathrm{fixed}}}
{M_{\mathrm{KV,req}}+M_{\mathrm{workspace,req}}}
\right\rfloor\right),
N_{\mathrm{scheduler}},N_{\mathrm{network}}
\right)
~~~

这是估算上界，不是压测结果。workspace 会随 batch 和 shape 变化，KV 会随长度变化；真实容量要从目标 runtime 的 profile 和请求长度分布校正。INT4 只有在权重显存是当前瓶颈时，才可能把释放的空间转成并发。

### 17.10.2 prefill 和 decode 的瓶颈不同

prefill 一次处理较长输入，矩阵乘占比通常较高；decode 每步处理少量新 token，
却要读取所有历史 KV，常常更受内存带宽、cache 访问和调度影响。W4A16 可能
改善权重读取或矩阵乘，但不能从权重压缩公式直接推出 TPOT 改善。

压测应至少分开报告：

- batch 1 和连续 batching；
- 短输入/短输出与长输入/长输出；
- prefill TTFT、decode TPOT/ITL 和端到端 P99；
- cache hit/miss、量化 kernel 和 fallback；
- 峰值显存、功耗、GPU 利用率和单位成功任务成本。

### 17.10.3 “最低卡数”与生产卡数不是一回事

假设每张卡为 80 GiB，只允许使用 85%，可用预算为 68 GiB。上一节的工作
负载用 450 GiB BF16 时，容量下界为 7 张；若 runtime 只支持 4 或 8 路 TP，
可选择 8 张。INT4 工作负载为 165 GiB，容量下界为 3 张；若同样受 TP degree
约束，可选择 4 张。这个 4 卡部署只说明拓扑取整，不包含 N+1 副本或滚动发布
所需的备用容量；故障余量要按副本和可用性目标另算。

所以容量报告要同时写：

1. 由显存分式得到的 raw minimum；
2. runtime 支持的并行 degree；
3. 节点内互联和跨节点带宽；
4. N+1 或滚动发布所需的备用空间；
5. 长上下文和峰值请求的实际余量。

只报告“从 8 卡降到 4 卡”而不说明这是哪一种卡、哪一种 batch 和哪一种
上下文分布，会误导采购和容量规划。

## 17.11 Native INT4 与其他低精度对象的组合

### 17.11.1 权重 INT4 不等于 KV INT4

权重量化和 KV 量化发生在不同生命周期。权重通常启动时固定，KV 在请求期间
按 token 增长；前者主要影响常驻空间，后者还影响 cache 读写、page 迁移和
长上下文质量。发布 manifest 应分别记录：

~~~text
weight_dtype
activation_dtype
accumulate_dtype
kv_k_dtype
kv_v_dtype
kv_scale_scheme
~~~

一个服务完全可能使用 INT4 weight、BF16 activation、BF16 accumulate 和 FP8
KV。把这些都简称为“INT4 推理”会掩盖实际误差路径。

### 17.11.2 speculative decoding

假设 draft model 一次提出 4 个 token，BF16 target 接受 3 个，INT4 target 只接受 2 个：接受比例从 3/4=0.75 降到 2/4=0.50。target 需要补做的工作可能变多，原来的 speculative 加速就可能缩小。

这个诊断量定义为：

~~~math
a=\frac{N_{\mathrm{accepted}}}{N_{\mathrm{proposed}}}
~~~

接受率不是质量指标。还要用相同 prompt、采样参数和停止规则比较最终分布、任务通过率、临时 KV 回收和实测 TPOT。draft/target 的模型版本、tokenizer 和验证协议也要一起记录。

### 17.11.3 多模态 encoder 和 projector

图像 encoder、音频 encoder、视频采样器和 projector 的张量形状与语言模型
不同。语言模型主体有 INT4 kernel，不代表 projector 或跨模态连接层也支持
相同的 group size 和 pack layout。

多模态评估要把输入处理、视觉/音频 token 数、projector、语言层、输出格式
分别计时。否则图像任务变慢或字段丢失时，无法判断问题来自 INT4 语言权重
还是前面的媒体处理链。

### 17.11.4 LoRA、adapter 和权重合并

把 LoRA adapter 叠加到 packed INT4 权重上有三种常见方式：

1. 发布前把 adapter 合并到高精度权重，再重新量化；
2. 保留 INT4 base，运行时用高精度低秩分支补偿；
3. 为每个 adapter 单独生成已经量化的 artifact。

三种方式在加载时间、显存、切换速度和质量上不同。若 adapter 合并后没有重新
校准，原来的 scale 可能不再适合；若运行时叠加，额外 GEMM 可能抵消 INT4
带来的收益。adapter revision 应进入 prefix cache key 和发布 manifest。

## 17.12 兼容性检查与可解释回退

### 17.12.1 启动阶段检查

启动时可以按下面的顺序验证，而不是等第一条线上请求暴露问题：

1. 读取 checksum 和 base model revision；
2. 检查 group size、axis、scale/zero-point dtype 和 pack order；
3. 检查每个模块是否有目标 GPU 支持的 kernel；
4. 检查 tensor parallel 分片是否满足 group 和 tile 对齐；
5. 用固定输入比较 golden logits 和结构化输出；
6. 运行一组短、长、代码、工具和多模态 warmup；
7. 记录实际 kernel、解包时间、峰值显存和 fallback。

“检查”在这里是工程验证过程的自然名称；它不是一个把复杂证据压成单个
布尔值的内部标签。不同失败应当保留不同原因。

### 17.12.2 运行时回退的几种类型

| 回退类型 | 典型原因 | 需要记录的证据 |
| --- | --- | --- |
| 模块级回退 | embedding、lm head 或 projector 无 kernel | module、dtype、kernel |
| shape 回退 | tile 或 group 对齐不满足 | shape、batch、parallel degree |
| 硬件回退 | compute capability 不匹配 | GPU 型号、engine 版本 |
| 数值回退 | overflow、异常 scale 或 logits 异常 | scale 分布、异常位置 |
| 任务回退 | 结构化或高风险任务质量不达标 | task slice、质量指标 |
| 资源回退 | KV 或 workspace 造成 OOM/抢占 | 显存、队列、cache 状态 |

如果所有回退都记成“INT4 failed”，团队会错误地重做量化；如果所有回退
都静默发生，团队又会把一个混合路径当成 native benchmark。

可以把覆盖率分母定义成“请求中所有目标线性层都走 native kernel 的请求数”。
固定一段 100 条请求的 trace，若 88 条全程命中、8 条因 shape 回退、4 条因
某个模块无 kernel 回退，则完整 native 请求覆盖率是 $88/100=88\%$；同一批
请求中另有 96 条通过质量验收，质量成功率则是 $96/100=96\%$。两个数字有同一
请求分母，却回答不同问题：前者说明执行路径，后者说明任务结果。若只有回退
请求质量下降，才进一步按请求配对检查；不能因为两者同批测量，就把 12% 的
回退直接称作 4% 质量损失的原因。

### 17.12.3 观测字段

一次请求的 trace 至少应能关联：

~~~text
request_id
model_revision
quant_artifact_revision
weight_dtype
activation_dtype
accumulate_dtype
kernel_path
fallback_reason
group_size
kv_dtype
prompt_tokens
output_tokens
ttft_ms
tpot_ms
peak_memory_gib
quality_slice
~~~

这些字段让人能够回答三个实际问题：请求用了哪条计算路径，花费了多少资源，
最终质量是否属于某个已知风险切片。没有它们，INT4 的线上收益和退化都很难
被归因。

## 17.13 发布、灰度与回滚

### 17.13.1 从离线 replay 到真实流量

发布过程可以按证据逐步增加真实因素：

1. 固定 replay：同一批请求比较 BF16 与 INT4 的 logits、任务结果和资源；
2. 压力测试：加入不同长度、batch、抢占、prefix hit 和并行拓扑；
3. shadow：复制真实请求但不返回 INT4 结果，观察真实输入分布和 fallback；
4. 低风险 canary：让短聊天或低风险请求使用候选路径；
5. 分任务扩大：依据代码、RAG、工具和长上下文的独立结果逐类扩大。

灰度不是为了得到一个漂亮的平均值。每个切片都要同时保留高精度基线，记录
请求分布、cache 状态、kernel 路径和失败样本。

### 17.13.2 回滚要回滚整套协议

假设 INT4 版本的 JSON 合法率从 98% 降到 91%，正确处理不只是替换模型路径。
至少需要：

~~~text
停止新 INT4 分配
  -> 保留已经提交的外部副作用记录
  -> 排空或拒绝不兼容的 prefix / KV cache
  -> 切回已验证的 model + engine + tokenizer/template
  -> 重新运行 golden replay
  -> 核对 usage、成本和失败请求
~~~

如果只替换权重而继续复用旧 cache，旧 cache 的 model revision、position、dtype
或 scale schema 可能已经不兼容。对于有工具副作用的 Agent，请先处理提交
状态，再处理可重算的语言状态。

### 17.13.3 版本组合

可以把发布版本表示为：

~~~math
R_{\mathrm{release}}
=
(
r_{\mathrm{model}},
r_{\mathrm{quant}},
r_{\mathrm{weight\_artifact\_schema}},
r_{\mathrm{kernel}},
r_{\mathrm{engine}},
r_{\mathrm{tokenizer}},
r_{\mathrm{template}},
r_{\mathrm{kv\_cache\_schema}}
)
~~~

发布版本中的任何一项变化都要经过兼容性判断。权重格式 schema 描述 packed
INT4 如何读取，KV schema 描述缓存 page 如何序列化；两者不能共用一个含糊的版本号。
旧 INT4 page、prefix cache 或
speculative 临时状态不能因为模型名字相同就直接复用。无法证明兼容时，清理
并重算通常比静默迁移更可靠。

用一个合成升级追踪这些版本。旧 worker 的字段为 base=`m42`、quant=`awq-g128-r7`、
weight schema=`pack-A`、kernel=`marlin-r3`、engine=`vLLM-build-r3`、tokenizer=`t12`、
template=`h5`、adapter=`none`、KV schema=`page-v3`。新 worker 将量化转换升级为
`awq-g64-r8`，并使用 `pack-B`。虽然 base revision、tokenizer 和 template 没变，
实际权重值和打包布局都变了，因此它不能把旧 worker 的权重 buffer 当成新 artifact；
也不能仅凭 KV tensor shape 相同就复用 prefix page。新权重会改变前缀计算出的 hidden
states，进而改变 K/V 数值。灰度初期为新 artifact 建立独立 KV namespace，让新 worker
重新 prefill；只有完成同版本 logits、cache 数值和任务回归，才讨论跨版本共享。

再看只升级 engine 的情况。若权重 artifact、kernel、位置编码、KV 序列化格式和 page
布局都未变，仍需先检查 engine 的 cache reader 能否解释旧 page；兼容表通过后，可用固定
prefix 比较旧 worker 解码和新 worker 恢复的 K/V、下一 token logits 及结构化结果。只要
其中任一字段未知，就先拒绝跨 worker cache hit 并重算。这一流程把“能读取文件”与
“计算状态可互换”分成两道门，也避免把新旧 runtime 的数值差异归咎于 INT4 算法。

speculative decoding 还需要记录 draft 与 target 的配对版本。若 BF16 target 对 4 个候选
token 接受 3 个，接受率是 $3/4=0.75$；INT4 target 接受 2 个，变成 $2/4=0.50$。这只是
提示候选路径发生变化的诊断量，不足以说明最终分布或任务质量变差；还要在相同 prompt、
采样参数和停止规则下比对最终输出、任务通过率、拒绝后 KV 回收和真实 TPOT。若只记录
“每次 draft 提出 4 个 token”，就会漏掉接受路径改变后 target 额外计算的代价。

因此 canary 的一条可审计记录至少要把请求路由、weight artifact revision、实际 kernel、
cache namespace、draft/target revision、接受数、回退原因和最终任务结果关联起来。新旧路径
并行期间，失败请求要保留原始 prompt、外部工具提交状态和可安全重放的输入；回滚只停止
新 INT4 admission 并收敛在途请求，不能清掉已提交副作用，也不能让新旧 cache key 再次碰撞。
这些是发布设计的合成演练，不代表某个 runtime 自动提供了跨量化版本的 cache 迁移能力。

可把灰度的执行和质量分别落到一段固定 trace：若 500 个候选请求中有 486 个请求
的全部目标线性层命中 native kernel，请求级覆盖率为 $486/500=97.2\%$；若其中
487 个最终通过任务验收，质量成功率是 $487/500=97.4\%$。即使覆盖率低于团队门槛，
也应按 `fallback_reason` 先定位 shape、模块或硬件原因，不能直接回滚量化参数；
反过来，质量过线也不能掩盖 kernel 覆盖门槛。每个数字都保留完整请求分母，失败
样本绑定 artifact、kernel 和 cache namespace 后，才有足够上下文决定停流、修复
兼容或更换候选版本。

## 17.14 一个可运行的容量与质量诊断 demo

下面的程序使用标准库建立一个教学账本。它不实现真正的 INT4 pack、CUDA
kernel 或模型评测，只把权重压缩、其他显存、卡数和任务质量分开列出。这样
读者可以先验证算术，再把实际 profiler 和回归结果替换进来。

输入是 BF16/INT4 权重空间、KV/workspace/通信/runtime 公共开销、单卡容量与可用比例、
各任务的验收分数和门槛，以及一个用于演示分支的 native kernel 覆盖率。输出把
总显存账、权重相关空间减少比例、容量卡数下界、失败任务和发布动作分开显示。程序只
使用 Python 标准库；可复制为 `native_int4_gate.py`，用 `python3 native_int4_gate.py` 查看
账本。**代码状态：静态审阅，未运行（2026-11-26）。**

~~~python
from math import ceil
from pprint import pprint


def worker_cards(total_gib, card_gib, usable_fraction):
    usable_gib = card_gib * usable_fraction
    return ceil(total_gib / usable_gib)


def total_worker_memory(weight_gib, common_memory):
    return weight_gib + sum(common_memory.values())


bf16_weight_gib = 400.0
int4_payload_gib = bf16_weight_gib * 4 / 16
scale_metadata_gib = 15.0
int4_weight_gib = int4_payload_gib + scale_metadata_gib

common_memory = {
    "kv_cache_gib": 20.0,
    "workspace_gib": 16.0,
    "communication_gib": 8.0,
    "runtime_gib": 6.0,
}

bf16_total_gib = total_worker_memory(bf16_weight_gib, common_memory)
int4_total_gib = total_worker_memory(int4_weight_gib, common_memory)

tasks = {
    "chat": {"quality": 0.975, "floor": 0.970},
    "code_json": {"quality": 0.965, "floor": 0.970},
}
quality_failures = [
    name for name, row in tasks.items() if row["quality"] < row["floor"]
]

diagnostics = {
    "bf16_total_gib": round(bf16_total_gib, 2),
    "int4_total_gib": round(int4_total_gib, 2),
    "int4_weight_reduction": round(1 - int4_weight_gib / bf16_weight_gib, 3),
    "bf16_min_cards": worker_cards(
        bf16_total_gib, card_gib=80.0, usable_fraction=0.85
    ),
    "int4_min_cards": worker_cards(
        int4_total_gib, card_gib=80.0, usable_fraction=0.85
    ),
    "native_kernel_ratio": 0.98,
    "quality_failures": quality_failures,
}

actions = []
if "code_json" in quality_failures:
    actions.append("retain_high_precision_for:code_json")
if diagnostics["native_kernel_ratio"] < 0.95:
    actions.append("inspect_kernel_fallback")
if diagnostics["int4_min_cards"] < 4:
    actions.append("check_topology_before_scaling_down")

recommendation = "selective_int4_rollout" if actions else "expand_int4_cohort"
report = {
    "diagnostics": diagnostics,
    "actions": actions,
    "recommendation": recommendation,
}
pprint(report, sort_dicts=False)
~~~

下面是按代码逐步手算的预期输出，未执行程序：

~~~text
{'diagnostics': {'bf16_total_gib': 450.0,
                 'int4_total_gib': 165.0,
                 'int4_weight_reduction': 0.713,
                 'bf16_min_cards': 7,
                 'int4_min_cards': 3,
                 'native_kernel_ratio': 0.98,
                 'quality_failures': ['code_json']},
 'actions': ['retain_high_precision_for:code_json',
             'check_topology_before_scaling_down'],
 'recommendation': 'selective_int4_rollout'}
~~~

容量部分可按代码输入复算：BF16 权重 400 GiB，INT4 payload 100 GiB，加 15 GiB scale/metadata 后是 115 GiB；其余公共开销合计 50 GiB，所以 worker 总量为 450 和 165 GiB。每张 80 GiB 卡按 85% 使用，即 68 GiB，可得到 7 张和 3 张的容量下界。权重空间减少约 71.3%，不是整机显存或吞吐减少 71.3%。

质量部分独立判断：chat 的 0.975 达到 0.970 门槛，code_json 的 0.965 未达到，所以失败列表包含 code_json。native kernel 覆盖率 0.98 高于示例门槛 0.95；INT4 卡数下界 3 小于拓扑约束 4，因此动作列表要求复核拓扑。输出建议是选择性灰度。这里的显存、质量和覆盖率均为合成输入，不能当作实测。

改动一个任务分数，只影响质量分支；改动 KV 预算，会改变容量卡数；改动 kernel 覆盖率，会改变 fallback 检查。程序演示的是门禁逻辑，不读取模型和 manifest，不计算长上下文 KV，不执行 INT4 pack，也不测 CUDA 性能。生产决策还需要真实请求 trace、未舍入的成功数/分母和目标硬件压测。

## 17.15 一个企业代码助手的完整取舍

假设代码助手使用 80 GiB GPU，worker 预留 15% 显存，支持 16K 输入、2K 输出和连续 batching；代码补丁必须编译并通过单元测试，工具 JSON 必须合法，外部副作用可追踪，RAG 引用要能回查。发布要支持滚动升级和安全回退。

**先算容量下界。**

沿用前面的账本，BF16 worker 约 450 GiB，按每卡 68 GiB 可用计算，容量下界为 7 张；若 TP 只能取 4 的倍数，按 8 张配置。INT4 worker 约 165 GiB，容量下界为 3 张；若同样受 TP 配置约束，按 4 张配置。这还没有 N+1 副本和滚动发布余量。若 BF16 与 INT4 两个池同时服务选择性路由，基础拓扑就至少按 8+4=12 张卡核算，而不是只报 INT4 的 4 张。

**再看质量门槛。**

用同一批 1,000 条离线请求比较 BF16 和 INT4：800 条聊天成功率为 0.975，200 条代码/工具任务为 0.965，两个切片门槛都是 0.970。若两桶使用同一端到端成功事件，加权成功率为 0.973，看起来通过总体门槛；代码/工具切片却没有通过，不能由聊天成绩抵消。如果聊天用主观 helpfulness、代码用编译通过率，这两个数更不能直接平均。

由此可以选三条路径：

1. 全部保留 BF16，接受资源成本；
2. 低风险聊天先走 INT4，代码、工具、金融数字等高风险请求仍走已验证路径；
3. 找出敏感层后做混合精度，再重新导出并回归。

选择第三条要同时评估更多 artifact 组合、kernel 覆盖、容量和回滚成本。如果少数层恢复后任务过线、kernel 仍命中且单位成功成本下降，复杂度才有收益。

**把选择变成发布流程。**

1. **冻结变量**：BF16 基线和 INT4 候选分别锁定 base revision、量化方法、group/scale、pack schema、保留层、kernel、engine、tokenizer、template、adapter 和 cache namespace。
2. **配对 replay**：相同 prompt、采样设置和停止规则跑两条路径，分别报告编译/测试、JSON、数字、引用、工具副作用、延迟、显存和实际 kernel；模型质量与执行覆盖率使用独立门槛。
3. **先 shadow，再 canary**：先确认真实流量的长度、语言和任务分类分布，再让低风险请求进入 INT4。未能可靠分类的请求默认走已通过的高精度路径；写入类工具在提交前还要校验权限与幂等键。
4. **按会话固定版本**：长对话已在 BF16 worker 累积的 KV，不能直接当成 INT4 worker 的通用状态。让会话留在原版本，或在安全边界重新 prefill 并使用新的 cache namespace；版本不能在一次外部工具执行中途切换。
5. **设置停止和恢复条件**：质量切片、OOM、P99、kernel 覆盖率或单位成功成本触发硬门槛时，停止新 INT4 请求，排空/安全取消在途请求，隔离 cache namespace，再整体切回已验证的权重、runtime 和配置。外部工具已经提交的副作用要通过业务幂等/补偿流程处理，模型回滚不能撤销它。

路由分类器本身也要验收。假设 1,000 条请求中有 200 条高风险任务，分类器漏掉 5%，约有 10 条误进 INT4；若这类请求在候选路径下的失败率假设为 30%，期望约 3 条失败。这个数字是规划演练，不是实测；上线前要测漏判率和各任务桶失败率，并为不确定分类保留安全默认路径。

最后把 GPU 时间、重试、验证和人工复核聚合到每个原始请求，再除以最终成功数。选择性路由还要把双 worker 池、利用率、KV 峰值和路由误判成本算进去。面试回答时可以用一句话收束：**我会先确认 INT4 artifact 的格式和目标 kernel，再用配对任务切片验证质量；只让过门槛的请求灰度，监控显存、延迟、fallback 和单位成功成本，任何硬门槛失败就连同 cache 与模型协议一起回滚。**

## 17.16 常见误区与定位路径

### 17.16.1 误区：四 bit 就等于显存只剩四分之一

四 bit 只描述权重 payload 的理想位宽，不等于运行显存只剩四分之一。实际显存还包括每组的 scale/zero-point、pack 元数据、未量化模块（embedding/lm head、norm、部分层）、激活、KV Cache、workspace、CUDA graph、通信 buffer 和 allocator 碎片；有些 kernel 还会把权重解包到临时高精度缓冲。容量估算应把权重按真实 artifact 字节数（含 metadata）计算，再分别列入 KV、激活和临时空间，并在目标 batch/上下文下测峰值。用参数量乘以 0.5 byte 推容量，通常会低估实际需求。

### 17.16.2 误区：native 代表训练时已经适配量化

不成立。“native”在不同项目里可能只表示预量化 artifact、原生文件格式、融合 kernel 或厂商提供支持，不等于模型训练时做过 QAT，也不保证训练过程见过量化噪声。是否 QAT、校准数据、量化算法、保留高精度模块和实际执行 kernel 都应查模型卡、manifest 和实现；同一个 INT4 名称下可能有 GPTQ、AWQ、RTN 或训练感知方法，质量与适配边界不同。不能因为模型标着 native 就跳过校准和任务切片验证。

### 17.16.3 误区：文件能加载就说明 group size 正确

文件可加载只说明张量形状和部分元数据能被读取，不代表 group size、scale axis、pack 顺序和 kernel 解释一致。错误的 scale 维度或权重排列有时仍能通过 shape 检查，却把噪声当成权重或把不同组的 scale 配错，表现为输出重复、乱码、数值异常或特定任务退化。上线前应做固定提示的 golden logits 对照、数字与 JSON 解析、代码执行/引用任务和长上下文测试；同时核对 artifact manifest 中的 group size、axis、bit packing、dtype 与目标 runtime 文档和实际加载日志。

### 17.16.4 误区：batch 1 的速度代表线上吞吐

不成立。INT4 kernel 可能只覆盖特定矩阵形状、group size、batch/sequence 组合和 GPU 架构；batch 1 的“最快”可能来自无竞争时的单请求延迟，线上 continuous batching 会把多个请求拼成混合形状，触发不同 kernel、padding、fallback 或调度等待。评估应报告目标并发、输入/输出长度分布下的 TTFT、TPOT/ITL、P50/P95/P99、吞吐、显存和失败率，并记录实际使用的 kernel 与 fallback 比例。只在 batch 1 测出的速度不能推出高并发容量或单位成功成本。

### 17.16.5 误区：量化后输出更短就是更快

不一定。输出变短可能是模型更早生成 EOS、拒答、格式生成失败、工具调用提前结束，或者内容被截断；这些情况下请求发送的 token 少了，但任务没有完成，可能还需要重试和人工处理。真实吞吐要看有效输出 token 与成功任务的比值，同时记录 finish reason、解析/格式成功率、重试次数和单位成功成本。量化导致的停止行为变化属于质量退化，不能因为“生成更快”而接受；应对比同一组输入的输出长度分布、任务成功率和失败切片。

### 17.16.6 误区：回滚只替换权重文件

量化 artifact 与 scale、kernel、engine 版本、tokenizer/template、adapter、KV Cache schema、prefix cache 和路由规则共同组成发布单元。只替换权重文件可能让旧 prefix cache 或已运行请求继续使用旧 state，产生版本不一致；若 kernel 或 runtime 也变了，原来的二进制缓存、CUDA graph 或量化 scale 布局可能不兼容；外部工具和已提交事务更不能靠回滚模型撤销。回滚要排空或隔离进行中的请求、使旧缓存失效、同步回滚协议与配置，并在灰度实例上验证质量和故障恢复，必要时对已发生的外部副作用单独核对。

### 17.16.7 从症状反推原因

| 症状 | 优先检查 |
| --- | --- |
| 显存下降但速度不变 | 是否先解包到 BF16，dequant 是否占用时间 |
| 单请求正常，高并发 OOM | KV、workspace、page 碎片和 batch 重排 |
| 只有代码/数字失败 | 敏感层、校准桶、output head 和格式约束 |
| 启动快但 TPOT 变慢 | fused kernel 覆盖、scale load 和内存带宽 |
| 只有某个并行度失败 | shard boundary、group 对齐和 tile shape |
| 新版本 cache 命中后异常 | model/quant/kernel/cache schema 版本 |
| 平均质量正常但用户投诉 | 任务切片、fallback 请求和高风险分母 |

排查时先确认实际执行路径，再做 K/V 或层级质量消融，最后才决定更换量化
算法。否则容易把 runtime 兼容问题误判为 INT4 数值问题。

## 17.17 资料、证据边界与延伸阅读

本章的容量数字用于讲清计算过程，不能替代目标 GPU 和真实长度分布的压测。官方文档能说明某个版本公开了什么格式、配置和 kernel 选择条件；论文或工程博客的性能数字只适用于它报告的模型、硬件、batch 和软件组合。生产结论要用锁定的 artifact 和同一批目标请求验证。

本章 demo 只计算教学账本，不实现 INT4 nibble pack、scale 解码、CUDA kernel 或真实模型评测。400 GiB、15 GiB 和质量分数都是合成输入，应替换成自己的 manifest、profiler 和回归数据。

**先看部署文档和工程示例。**

1. [TensorRT-LLM 1.2.0 Quantization](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/quantization.html)：固定版本文档列出 W4A16/W4A8 GPTQ/AWQ 等路径和模型支持矩阵；需按目标模型、硬件与 engine 核验。
2. [vLLM stable Quantization](https://docs.vllm.ai/en/stable/features/quantization/)：动态文档，访问日期为 2026-11-26；量化格式及硬件支持矩阵会随版本变化。
3. [vLLM Kernel Backends](https://docs.vllm.ai/en/latest/features/quantization/kernels/)：访问日期为 2026-11-26；说明 WNA16 类型、kernel 选择条件、启动日志和 shape/layout 兼容边界。
4. [torchao 0.17 Quantized Inference](https://docs.pytorch.org/ao/stable/workflows/inference.html) 与 [Int4WeightOnlyConfig](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int4WeightOnlyConfig.html)：当前 stable 文档列出 group size、配置版本和 packing format；接口支持不代表其他 serving runtime 兼容。
5. [PyTorch INT4 inference deployment example](https://pytorch.org/blog/accelerating-llm-inference/)：Llama 3.1 8B/H100 的 batch 对照示例；性能数字绑定其 software stack、硬件和 workload。
6. [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)：量化和导出工具入口，具体能力要按所用版本与目标 engine 核验。
7. [Transformers bitsandbytes Quantization](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)：动态文档，访问日期为 2026-11-26；介绍 4 bit 加载接口，使用时锁定 Transformers 和 bitsandbytes 版本。
8. [llama.cpp](https://github.com/ggml-org/llama.cpp)：本地推理 runtime 的量化格式和实现入口，不能与 GPU engine 的 pack layout 直接混用。

**再看方法论文。**

9. [GPTQ](https://arxiv.org/abs/2210.17323)：利用近似二阶信息的后训练权重量化；结果绑定作者校准和评测配置。
10. [AWQ](https://arxiv.org/abs/2306.00978)：激活感知的权重量化研究，重点是通道等价缩放；不意味着保留少数权重为高精度。
11. [MARLIN](https://arxiv.org/abs/2408.11743)：W4A16 执行 kernel 的研究；性能数字绑定作者 GPU、层形状、batch 和软件栈。
12. [LLM-QAT](https://aclanthology.org/2024.findings-acl.26/)：通过教师生成数据和 logits 蒸馏研究低比特训练路径；实验不证明任意 serving kernel 兼容。
13. [QLoRA](https://arxiv.org/abs/2305.14314)：4 bit 基座与低秩微调的研究入口；训练/微调语境不等于 serving kernel 契约。
14. [PyTorch FakeQuantize 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.ao.quantization.fake_quantize.FakeQuantize.html)：核对训练时 fake quant 的量化/反量化模拟和 observer 状态；API 文档不等于完整 LLM QAT 配方。
15. [A Survey on Model Compression for Large Language Models](https://aclanthology.org/2024.tacl-1.85/)：用作量化路线与评测指标的分类地图；算法细节回到原论文核对。

阅读时分清三类证据：runtime 文档回答“这个版本声明支持什么”；论文和工程文章回答“某组特定设置测到了什么”；生产压测回答“你的 artifact 在目标 workload 上实际发生什么”。三类证据互相补充，不能互相替代。

## 17.18 本章小结

Native INT4 不是一个文件后缀，而是一条从量化产物到线上任务结果的完整执行路径。

1. 先分清权重 payload、激活、累加精度和 KV dtype；“4 bit 模型”没有说明全部执行细节。
2. 用显存账本核对权重、scale、KV、workspace、通信和余量，再算容量下界；并发与速度仍取决于实际瓶颈。
3. GPTQ/AWQ 说明权重怎样生成，W4A16 kernel 说明权重怎样执行；group、pack、shard 和 runtime 必须互相兼容。
4. 用覆盖业务输入的校准集和任务切片做配对验收。困惑度或 logits 变化能帮助定位，不能替代代码、数字、JSON、引用、工具和安全门槛。
5. 发布时记录 artifact、kernel、engine、tokenizer、template、adapter 和 cache 版本；灰度失败时整体恢复已验证组合。
6. 比较方案时用同一请求 cohort 核算 GPU 时间、重试、人工复核和最终成功数，判断单位成功任务成本是否真的下降。

面试时可以按“**容量账本 → artifact/内核兼容 → 任务质量门槛 → 灰度观测 → 回滚和成本**”的顺序回答。这样既能解释 INT4 如何省权重空间，也能说明为什么省下的空间不一定自动变成更快、更便宜或更可靠的服务。

## 本章面试题

**Q1：“native INT4”是什么？四个容易混淆的概念是什么？**
回答要点：native_INT4 更像一组联合部署契约：预量化权重 artifact、scale/zero-point 与 group/pack 布局、目标硬件/GEMM kernel、runtime 与实际执行路径；它不等于训练时一定做过 QAT，也不等于在线把 BF16 权重临时量化。要区分量化算法（GPTQ/AWQ/QAT）、artifact 格式（group size/axis/pack）、执行 kernel（W4A16/W4A8/融合）和模型 tokenizer/模板/线性层覆盖，不能从名称推断其他三项。

**Q2：INT4 对称/非对称量化、group size 和 pack layout 怎样影响误差与性能？**
回答要点：对称量化用 scale 映射到对称整数范围，非对称增加 zero point 以适配偏移分布；group size 越小越能贴合局部范围、降低误差，但每组的 scale/zero 存储、加载和解包开销上升；pack layout 规定多个 INT4 如何打包及 scale 轴，必须与 kernel/ABI 匹配。要同时考虑 outlier、数值误差、显存/带宽、kernel 形状和硬件支持，不能只看 bit 数或 group 越小越好。

**Q3：PTQ、QAT 与 native INT4 artifact 是什么关系？GPTQ/AWQ 各做什么？**
回答要点：PTQ 在训练后用量化算法和校准集生成 artifact；GPTQ 用二阶近似/误差传播逐层补偿权重误差，AWQ 利用激活感知的等价通道缩放保护重要权重；QAT 在训练/微调中模拟量化噪声让模型适应。native artifact 是这些方法产出或其格式转换后的可部署包，需记录算法、校准、group/layout/kernel；不能把 native 标签等同于 QAT 或质量保证。

**Q4：W4A16、W4A8 等执行路径有什么不同？为什么 kernel 覆盖率决定真实收益？**
回答要点：W4A16 权重 INT4、激活 FP16/BF16，主要省权重存储/带宽并依赖解包+高精度 GEMM；W4A8 激活也降到 8 位，需融合反量化/低精度 GEMM 且受 scale/累加/硬件支持；若新增算子或层不支持，会回退到高精度或慢路径。真实收益取决于目标模型各层（linear、MoE、attention）在目标 batch/序列/shape 上是否走快速 kernel，以及解包、scale 读取、通信和显存节省是否对准瓶颈。

**Q5：artifact manifest 与血缘链要记录什么？为什么“文件能加载”不等于语义兼容？**
回答要点：manifest 至少含 base model/revision、tokenizer/template、量化算法/校准集、group size/axis、对称性/scale 布局、pack/bit 顺序、保留高精度模块、ABI/kernel/runtime/硬件和回滚版本；血缘连接原始 checkpoint→校准→artifact→部署配置。损坏的 scale 轴/pack 或错配 tokenizer 可能仍通过 shape 加载，却造成输出退化/重复/格式错误；用 golden logits、JSON/工具、代码/引用和长上下文切片验证。

**Q6：校准数据怎样选？层敏感性和保留高精度模块如何决定？**
回答要点：校准数据覆盖目标语言、任务、代码/数字/JSON、长上下文、多模态和异常值分布，记录来源/模板/长度并与测试隔离；层/模块敏感性可通过逐层误差、替换高精度消融和质量回放定位，embedding/LM head、第一/特定投影或高敏感模块可能需要保留 FP8/BF16。不要只用短自然语言平均误差决定，也不要把所有模块一刀切到 INT4；要兼顾 kernel 覆盖与部署收益。

**Q7：INT4 质量、容量和延迟评估为什么不能只看困惑度或 batch 1？**
回答要点：INT4 可能平均语言建模分接近，却在代码执行、JSON/工具参数、引用、长上下文和安全切片退化；同时权重变小不保证峰值显存/并发提升，因为 KV/激活/workspace/scale metadata 和 kernel 回退仍在。评估要固定高精度基线/请求协议/解码，分任务切片看成功率与格式，并在目标并发/长度下测 TTFT/TPOT/P99、显存、吞吐、actual kernel、fallback 和单位成功成本。

**Q8：native INT4 的灰度、回滚与企业代码助手案例应怎样处理？**
回答要点：先按任务/风险路由，关键或不确定任务保留高精度路径；成对回放质量/协议/安全，灰度观察显存、延迟、fallback、拒绝和成本，并设置质量/安全硬门槛。回滚必须连同权重、scale/layout、kernel/runtime、tokenizer/template、adapter、KV/prefix cache schema 和路由配置一起版本化，排空在途请求并核对已提交的外部工具副作用。案例中要按容量→artifact/内核兼容→质量门槛→灰度观测→回滚/成本顺序回答，承认未测边界。
