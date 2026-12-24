# 第 16 章：低精度 KV Cache：FP8 工程基线与 FP4 前沿

假设你接手一条长上下文服务：128K 请求常因 KV Cache 占满显存而排队。把 KV 改成
FP8 后，同一块 GPU 能接纳更多活动请求；但长文档引用变差，每生成一个后续 token
所需的时间几乎没动。
这三个现象并不矛盾：位宽影响缓存容量，K/V 的舍入影响 attention，转换与 kernel
决定算得是否更快。下面把它作为教学用排查场景，沿着“容量—数值—执行—上线”逐步找原因。

权重通常在服务启动时加载一次；KV Cache 则随着每个活跃请求的上下文和输出不断
增长。短请求时，权重显存可能是主要开销；到了长上下文、高并发、RAG、多轮对话或
Agent 工具历史场景，KV Cache 往往变成增长更快的动态账本。

FP8 KV Cache 的目标是把 K/V 历史从更高精度 payload 换成 8 bit 浮点表示，从而
减少每 token 的缓存字节数，为更多请求、更多上下文或更少的 GPU 留出空间。但它
不是简单地把 `dtype` 改成 `float8`：K 和 V 的误差路径不同，scale 可能按层、head、
channel 或 block 保存，page 迁移和 prefix sharing 要携带这些 scale，runtime 还
可能因为硬件或 shape 不支持而回退到高精度或慢路径。

本章以 FP8 作为工程主线：从 KV 的计算动机开始，建立显存公式，再展开 FP8 的数值
和 scale、K/V 不对称、静态/动态校准、分页 cache 生命周期、kernel 性能、长上下文
评估、租户路由、回退和发布；最后把近期 FP4 KV 实现与论文作为实验前沿对照。读者
最终要能回答的不是“低精度能省多少显存”，而是“在哪类请求上，付出什么质量和工程
代价后，显存收益是否值得”。

通用量化对象、校准和质量门槛框架见[第 7 章](07-量化与模型压缩.md)；KV 活动状态、
容量池、分页和复用由[第 3 章](03-kv-cache与内存管理.md)主讲。权重 FP4 和 native
INT4 artifact 分别见[第 15 章](15-fp4-mxfp4-nvfp4.md)与[第 17 章](17-native-int4与原生量化部署.md)。
本章以 FP8 KV 的数值表示与在线状态生命周期为主，不把 FP4 前沿写成已成熟的生产
路径；第十五章讲的是权重格式，不能把权重 FP4 与运行中的 KV 状态量化混为一谈。

## 16.1 为什么先量化 KV，而不是只量化权重

### 16.1.1 KV 是随请求增长的动态空间

自回归生成时，当前 token 的 query 需要和历史 token 的 key/value 交互。如果每个
decode step 都重新计算历史 K/V，会重复做大量工作；因此 runtime 会把已经计算的
K、V 保存起来，下一步只计算新 token 的状态并读取历史 cache。

权重显存近似固定，KV 则与以下因素相乘：

1. 层数；
2. 活跃请求数；
3. 每个请求的上下文和已生成 token 数；
4. KV head 数和 head dimension；
5. K 与 V 两份状态；
6. 每个元素的存储字节数、scale、page metadata 和对齐。

因此，服务即使能成功加载模型，也可能在长请求逐渐进入后耗尽显存。FP8 KV 的
第一目标常常不是让单请求 kernel 变快，而是让系统在同一 GPU 预算下保持更多
active sequence，减少抢占/重算，或者承载更长的有效上下文。

### 16.1.2 KV 量化和权重量化不是同一个实验

权重量化通常在服务启动前完成，量化误差对每个请求重复出现；KV 量化发生在请求
执行期间，scale 和 page 有生命周期，误差随着历史状态被后续 attention 读取。
两者的校准数据、回退方式和故障模式不同。

一个“FP8 模型”可能只表示权重使用 FP8，也可能表示权重、激活和 KV 都使用 FP8。
一个“FP8 KV”也不一定表示 K、V、scale、累加和输出 logits 都是 FP8。发布 manifest
必须把对象拆开记录，否则不同团队对同一个 precision 名称的理解会不一致。

### 16.1.3 低精度的收益有三种

FP8 KV 可能带来：

- **容量收益**：每个 KV token 占用更少显存，接纳更多并发或更长上下文；
- **带宽收益**：读取历史 K/V 的 payload 更小，某些硬件路径可能降低 decode 带宽
  压力；
- **调度收益**：较少的 OOM、抢占和重算，让 continuous batching 更稳定。

这三种收益不一定同时发生。如果 runtime 需要在每一步解包和转换，payload 变小
可能只改善容量而不改善 TPOT；如果质量回退增加重试，系统总成本可能反而上升。
因此上线实验应把三项收益拆开观测：显存池可接纳的活动 token、decode 时实际读取
的 cache bytes 与 ITL、以及抢占/重算和排队变化。只有容量下降、工作集确实转成更多
有效请求、且任务质量仍通过时，才能把它们合并成业务收益。

## 16.2 KV Cache 显存公式和数量级

### 16.2.1 基本公式

先从一条正在生成的请求算起。假设模型有 64 层、8 个 KV head、每个 head 维度
为 128，缓存用 BF16 保存。每个 token 在每层写入一份 K 和一份 V，因此每增加
一个 token，就新增 $2\times8\times128\times2=4,096$ 字节/层；乘 64 层后是
262,144 字节，也就是 256 KiB。若请求积累到 32,768 个 token，逻辑 payload
约为 8 GiB。这个数还没有加 page 尾槽、scale、对齐和运行时预留。

~~~math
m_{\mathrm{token}}
=2\times64\times8\times128\times2
=262144\ \mathrm{bytes}
=256\ \mathrm{KiB}
~~~

把这个现场账扩展到更多请求时，只需把层数、活动请求、每条请求保存的 token、
KV head 数、head dimension 和每个值的字节数乘起来。标准 MHA/GQA/MQA 路径可先
用下面的下界估算：

~~~math
M_{\mathrm{KV}}
\approx
2LBTH_{\mathrm{kv}}D_{h}b
~~~

这里 $L$ 是层数，$B$ 是同时活动的序列数，$T$ 是每条序列保存的 token 数，
$H_{\mathrm{kv}}$ 是 KV head 数，$D_h$ 是每个 head 的维度，$b$ 是每个值的字节数；
前面的 2 对应 K 和 V。$b=2$ 对应 BF16/FP16 的理想 payload，$b=1$ 对应 8 bit
payload 的理想情况。公式把所有序列长度近似为同一个 $T$；有长短请求混跑时，
应把实际 token 总数相加，而不是用请求条数乘短请求的平均长度。

例如 query head 固定为 32，MHA 使用 32 个 KV head，而 GQA 模型使用 8 个 KV
head，其他维度不变时，公式中的 $H_{\mathrm{kv}}$ 让后者每 token payload 是前者的四分之一。
这个差异来自模型的注意力结构，不能在部署时把普通 MHA checkpoint 仅靠一个
serving 开关改成 GQA；必须使用按该结构训练或转换、并经过质量验证的权重。关于
分页和池容量怎样把这些逻辑字节映射到显存，见[第 3 章](03-kv-cache与内存管理.md)。

这个式子没有计入 scale、page table、alignment、allocator 碎片、通信 buffer、
临时 workspace 和 runtime 预留，因此它只能帮助判断数量级。

### 16.2.2 一个 1M 上下文的计算

沿用上节模型结构，每 token 的 BF16 KV payload 是 256 KiB。一条 128K 上下文请求
约占 32 GiB；同一请求扩展到 1M token，则约占 256 GiB。改用理想 FP8 payload
后，数字约减半为 128 GiB，但还要加 scale 和 metadata。这些数帮助判断容量级别，
不能当成某张卡能承载该请求的承诺。

~~~math
256\ \mathrm{KiB}\times 131072=32\ \mathrm{GiB},
\qquad
256\ \mathrm{KiB}\times 1048576=256\ \mathrm{GiB}
~~~

用通用公式核对同一个 128K 例子，取 $L=64$、$B=1$、$T=131072$、
$H_{\mathrm{kv}}=8$、$D_h=128$、$b=2$：

~~~math
M_{\mathrm{BF16}}
\approx
2LBTH_{\mathrm{kv}}D_hb
=32\ \mathrm{GiB}
~~~

长度翻八倍时，状态字节也翻八倍；并发 $B$ 从 1 增到 4 时，同样会再乘四。也就是
四条各 128K token 的请求，在这个示例模型下仅 BF16 payload 就约占 128 GiB。对
在线服务而言，“模型最长支持 1M context”因此不是一个只由模型配置决定的承诺：还
要说明同时有多少条长请求、其中多少层保存完整历史，以及显存中为权重、activation、
CUDA graph、通信和碎片留了多少空间。调低 KV 精度能缩小这项账，但不能消除其它
内存占用，也不能保证调度器一定把释放出的空间分配给目标请求。

这些数字不是某个模型的容量承诺。真实模型可能使用 MLA、滑动窗口、混合 attention、
递归 state 或不同的 cache layout；即便公式成立，服务也必须用 runtime 实际分配的
bytes 和真实长度分布校准。

长度分布还决定应该用什么“平均请求”做估算。假设 10 条活动请求中有 9 条各保存
2,048 token，另 1 条保存 131,072 token，则总计是
$9\times 2,048+131,072=149,504$ token。在前述 256 KiB/token 的模型上，逻辑 BF16
payload 为 $149,504/4,096=36.5 \mathrm{GiB}$；若错误地拿短请求的 2,048 token 代表全部
请求，就只会估到 5 GiB。长请求只占请求数的十分之一，却主导了状态字节。容量实验
因此要保留按输入长度、生成长度、并发和 cache hit 分桶的联合分布，不能只看模型
最大 context 或单一平均长度。

### 16.2.3 加上 scale 和 page metadata

先看一个只用于理解比例的简化 block：里面有 128 个 FP8 payload 值，共 128 字节；
若这组值另存 4 字节 scale 和 4 字节 metadata，总计 136 字节，平均每个数是
1.0625 字节，比理想的 1 字节多 6.25%。真实实现的 scale 数量、元数据格式和对齐
方式各不相同，这个例子只说明 payload 位宽不等于设备上的最终平均字节数。

一般来说，若每个 block 有 $n$ 个 K/V 元素，payload 每元素占 $b_q$ 字节，每个
block 需要 $b_s$ 字节 scale 和 $b_m$ 字节 metadata，则平均 bytes/element 可以这样算：

~~~math
b_{\mathrm{avg}}
=
b_q+\frac{b_s+b_m}{n}
~~~

$n$ 越小，每个 block 分摊到单个数值上的 scale 开销越大；$n$ 越大，scale 开销
越低，但一个 scale 要覆盖更大的局部动态范围。K 和 V 若使用不同 scale 或不同
block 组织，应分别建立账本，不能只把总 payload 除以二就宣布“节省一半”。

还要区分“逻辑 cache payload”与“设备上 KV 池的预留容量”：前者由已保存的张量
元素数计算，后者还受 page 尾槽、共享块、缓存池预留和运行时工作区影响。若在
payload 公式里已经按 block 加入 scale，随后又把同一份 scale metadata 从整个显存
预算扣一次，就会重复计费；反过来，若只算 payload，又把池的全部剩余空间都当成
可容纳完整请求，也会高估并发。第 3 章负责池、分页和活动请求账本；这里的公式只
负责给后文 FP8 的数值表示和比例估算提供共同单位。

## 16.3 FP8 表示、scale 和量化公式

### 16.3.1 FP8 不是一个唯一精度

先看一次具体转换。某组 K/V 中最大的绝对值是 500，准备存入最大有限值为 448 的
E4M3。为了不让最大值超出范围，scale 取 $500/448\approx1.1161$：500 除以它后
落在 448；组内另一个值 1 除以它后约为 0.896，E4M3 最近的可表示值是 0.875，
再乘回 scale 得到约 0.9766。它的绝对误差约 0.0234。这个算例让我们看到：写进
cache 的 8 bit 码值本身不保存原始数，读取时还要用同一 scale 解释它。

FP8 不是一种唯一的数值范围。OCP 常见的两种编码都占 8 bit，但指数位和尾数位分配
不同：

| 格式 | 指数字段/尾数字段 | 最大有限绝对值 | 最小 normal | 最小 subnormal | 特殊值与取舍 |
| --- | --- | ---: | ---: | ---: | --- |
| E4M3 | 4 / 3 bit | 448 | `2^-6` | `2^-9` | 没有 Inf 编码，只保留 NaN 编码；精度较细、范围较窄 |
| E5M2 | 5 / 2 bit | 57,344 | `2^-14` | `2^-16` | 有 Inf 和 NaN；范围更大、相邻数间隔更粗 |

以上编码值来自[OCP OFP8 v1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf)；
[FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)介绍了两种格式为何
按范围和精度分工。OCP 规范定义编码和转换规则，却不替 runtime 决定 scale 怎样
计算、怎样保存，也不保证 attention kernel 能直接读取这种格式。还要区分 OCP 编码
与 FNUZ 变体：ROCm 和 PyTorch 分别列出这些 dtype，特殊值编码规则并不完全相同。
部署记录至少要写明具体 variant、转换方式和 runtime/backend，而不能只写 float8。
[ROCm 类型表](https://rocm.docs.amd.com/en/docs-7.2.3/reference/precision-support.html)
与 [PyTorch dtype 说明](https://docs.pytorch.org/docs/main/tensor_attributes.html)
可用于确认对应平台的类型名称和边界。

把刚才的过程写成通用账本：每个原始值 $x_i$ 先除以它所在组的 scale，映射到 FP8
码表；读取时再把 FP8 码值解码并乘回同一个 scale：

~~~math
q_i=Q\left(\frac{x_i}{s_G}\right),
\qquad
\hat{x}_i=s_GD(q_i),
\quad i\in G
~~~

这里 $s_G$ 是反量化时相乘的 scale；有些 API 保存的是它的倒数，所以不能只看字段名。
真实系统还要说明 scale 是静态、动态、per-tensor、per-head、per-channel 还是
per-block，以及溢出时是否饱和。对于 E4M3，若反量化 scale 为 $s$，最大有限重构
幅值约为 $448s$，最小 subnormal 约为 $2^{-9}s$；低于它的输入可能变成零，超出
范围的结果则取决于转换路径。

### 16.3.2 scale 粒度的取舍

**Per-tensor scale** 元数据少、kernel 简单，但一个异常值可能让整个 tensor 的
普通值只占很小的有效范围。

**Per-layer/head scale** 能适应层和 head 之间的分布差异，元数据仍相对可控；但
page 和 kernel 要知道每个 layer/head 的索引。vLLM v0.32.0 与当前文档都区分
per-tensor 和 per-attention-head scale；当前文档仍将 per-head 限定在 FlashAttention
backend，并要求 `llm-compressor` 校准路径。当前文档还提供按层号或 attention
layer 类型跳过量化的选项，便于把敏感层留在原生精度。这里的 per-head scale 不是
KIVI 的 K-per-channel，也不能推断其他 runtime 具有相同配置。
[vLLM Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)

还要注意格式名与具体实现值可能对不上：SGLang 当前文档的 FP8 表把 E4M3 最大
绝对值列为 240，而 OCP OFP8 v1.0 对 E4M3 的最大有限值是 448。部署时不要仅凭
`e4m3` 名称推断两条路径使用同一 variant；应核实实际 dtype、scale 方向、饱和
行为和 attention kernel。SGLang 文档会随 main 分支变化，目标版本应锁定 commit。

一个小例子可以看出粒度为什么影响数值分辨率。假设两个 KV head 的最大绝对值分别
为 448 和 0.448，使用 E4M3、反量化相乘 scale，并在第二个 head 中关注 $x=0.001$。
若两头共用一个 scale，第一头决定 $s=448/448=1$；$0.001/s=0.001$ 已接近
E4M3 的最小 subnormal $2^-9\approx 0.001953$，最近码为该 subnormal，反量化误差约为
$0.001953-0.001=0.000953$，相对误差约 95.3%。若每头独立，
第二头的 scale 是 $0.448/448=0.001$，此时 $x/s=1$，可以落在更密集的普通数值
格点上。代价是每头保存和加载 scale，并要求写入、读取路径按相同 head 解释。
这个构造例只展示动态范围差异；它不证明 per-head 对所有模型都更准确，也没有计入
校准偏差、scale metadata 和 kernel 开销。

**Per-block scale** 让局部范围更紧，通常有更好的重构精度；代价是 scale 读取、
对齐和 page metadata 增加，block 太小还会影响带宽。

没有脱离模型、硬件和 workload 的绝对最佳粒度。应把 scale 开销、量化误差和
实际 attention kernel 时间同时测量。

### 16.3.3 静态、动态和校准 scale

静态 scale 在运行前从代表性校准集估计，cache 写入和读取比较简单；动态 scale
可以适应当前请求，却需要在写入或 block 完成时统计 range，并保证迁移、恢复和
共享前缀时使用同一解释。

scale 太小会导致异常值饱和或裁剪，scale 太大会让常见值的分辨率不足。可以用
分位数、最大值、滑动统计或 outlier-aware 规则估计，但每种方法都改变了误差、
metadata 和实现成本。校准集若只有短英文文本，不能证明长代码、数字、工具结果
和多模态 token 的 scale 足够稳定。

| scale 路径 | 何时确定 | 优点 | 主要代价或失效方式 |
| --- | --- | --- | --- |
| 固定默认值 | 运行时始终使用预设值，例如 vLLM 文档中的默认 `1.0` | 不需收集统计量，启动和写入逻辑简单 | 若量级不匹配会频繁饱和或浪费有效范围；只能作为明确记录的 baseline |
| 离线校准后冻结 | 用代表性样本估计，再固定在模型/runtime 配置中 | 不在每个 token 上求 amax，读写稳定；可以按 attention head 区分 | 请求长度、领域、RoPE、模态或模型版本变化会造成校准漂移 |
| 当前数据动态 amax | 在每个 tensor/组写入时统计当前最大值并求 scale | 可适应当前输入范围 | reduction 与额外内存流量有成本；如果旧值和新值共享被更新的 scale，必须重编码旧 payload |

NVIDIA Transformer Engine 2.21.0 的 FP8 Current Scaling 文档给出一般 tensor 量化
机制：计算 amax、把数据缩放到 FP8 范围、按 round-to-nearest-even 转换；该 recipe
需两次读 tensor（一次求 amax、一次转换）。这是理解动态 scale 代价的例子，不等于
Transformer Engine 提供同一套 KV-cache runtime。

还要区分“运行前校准”和“生成时更新”：如果一组已写入的 K/V 共用同一个 scale，
新增 token 导致 scale 改变时，旧 payload 也必须重编码，否则旧字节会按新 scale
反量化。另一种做法是固定 scale、把未完成的小组暂存在高精度，或按 token/更细的
单元各存 scale；它们分别付出饱和风险、临时内存或 metadata/kernel 成本。vLLM
v0.32.0 文档公开了数据集校准和 per-head 路径，未校准时默认 scale 为 1.0；当前
文档另提供敏感层跳过选项。具体 scale 的计算、保存、加载与跳层行为仍须按部署
release 核实，不能只凭最新文档推断旧版本。

## 16.4 K 和 V 为什么不能默认使用同一种策略

### 16.4.1 K 影响 attention 分数和权重分配

生成一个新 token 时，模型会用它的 query 与历史位置的 key 计算匹配分数；softmax
把这些分数变成总和为 1 的注意力权重，再用这些权重混合历史 value。可以先把 key
理解成“这个历史位置与当前 query 有多匹配”的表示，把 value 理解成后续要取回的
内容表示。KV Cache 保存了历史 key/value，后续 token 才不必重新计算整段历史。

先看两个历史位置。当前 query 对它们算出的 logits 是 $[1,0]$，softmax 后注意力
权重约为 $[0.731,0.269]$。如果量化 K 让第一个 logit 从 1 变成 0.7，权重会变成
约 $[0.668,0.332]$。排序没有变，但模型分给第一处历史信息的权重少了约 0.063。
这个变化会影响后面取出的内容，因此检索位置、引用证据和长文档问答值得单独检查。

用一个小算式复核：$e^1\approx2.718$，所以第一处权重为
$2.718/(2.718+1)\approx0.731$；扰动后 $e^{0.7}\approx2.014$，权重为
$2.014/(2.014+1)\approx0.668$。一般情况下，Key 进入 query-key 相似度：

~~~math
S_{t,j}=\frac{q_t k_j^{\mathsf T}}{\sqrt{D_h}}
~~~

因此 K 量化误差先改变 logits，再影响 softmax 如何在历史位置之间分配权重。所有
位置的 logit 同时加上同一个常数时，softmax 不变；真正需要关注的是相对误差。

### 16.4.2 V 影响聚合内容

现在固定上面的注意力权重 $[0.731,0.269]$，令两个位置的 value 是 $[1,0]$，
输出就是 0.731。如果 K 没有变化、只把第一个 V 值从 1 量化成 1.1，输出会增加
$0.731\times0.1=0.0731$。也就是说，V 误差不一定改变模型“看哪里”，却会直接
改变从所看位置聚合出的内容；数字、代码符号、工具参数和引用片段都可能因此受损。

一般的加权聚合可写成：

~~~math
z_t=\sum_j a_{t,j}v_j
~~~

所以 K 误差和 V 误差要分开诊断：K-only 试验看 attention 分布、证据位置和排序；
V-only 试验看数值或字段是否进入聚合表示后发生变化。两个位置的例子只是解释误差
怎样传播，不是模型准确率预测；真实网络还包含多头聚合、层间传播和非线性。

对小扰动，可以用下面的近似把变化拆开：注意力权重的变化取决于各位置 logit 的
相对变化；最终输出同时受权重变化和 V 本身变化影响。

~~~math
\delta a_j
\approx
a_j\left(\delta S_j-\sum_k a_k\delta S_k\right)
~~~

~~~math
\delta z
\approx
\sum_j \delta a_jv_j+\sum_j a_j\delta v_j
~~~

这些近似式用于提出消融和排查假设，不是最终任务分数的预测公式。

### 16.4.3 代表方案各自解决什么问题

KV 量化研究的共同经验不是“K 总比 V 敏感”，而是 K/V 分布、使用方式和在线写入
约束可能不同，需要实测后再决定分组轴与 scale。以下代表工作针对不同 bit 数和目标：

| 方案 | 要解决的问题与机制 | 作者报告的证据 | 代价、边界与对 FP8 的启示 |
| --- | --- | --- | --- |
| [KIVI，2-bit](https://arxiv.org/abs/2402.02750) | 作者在测试模型中发现 K 有少数固定 channel outlier、V 无同样模式；于是 K 沿 channel 量化，V 按 token 量化。K 的一组值跨多个 token，不能直接按生成顺序追加，因此未满组的数据暂留高精度，组满后再量化 | 在指定 Llama、Falcon、Mistral 与任务上，作者报告包含权重的峰值内存最多降低 2.6×、batch 最多扩大 4×、吞吐提高 2.35–3.47× | 这是极低 bit 的非对称方法，要求分组缓冲和专用读写路径；结果不能推成 FP8 必须采用相同轴，但支持先分别诊断 K/V 的理由 |
| [KVQuant，3-bit](https://arxiv.org/abs/2401.18079) | 处理超长上下文中的 key 通道 outlier 和 RoPE 后通道位置变化；结合 pre-RoPE per-channel K、按层敏感度分配的非均匀码本，以及逐向量 dense/sparse outlier | 作者在指定 LLaMA、Llama 2/3 和 Mistral 模型上报告，3-bit 时 Wikitext-2/C4 perplexity 增量低于 0.1，并给出百万级 context 容量实验 | 需要校准、特殊表示和自定义 CUDA kernel；论文的低 bit、语料和上下文容量不能与通用 FP8 serving 直接比较 |
| [vLLM FP8 KV 配置](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/) | v0.32.0 文档公开 per-tensor 与 per-attention-head scale；head 粒度需校准路径且只支持指定 backend。FlashAttention 3 的 FP8 路径还把 Q 纳入 FP8 attention 计算 | 这是该版本公开接口和实现约束，不是独立准确率结论 | per-head 并非 per-channel；不同后端的 Q/K/V 计算路径不同。评测时需固定 backend，否则不能把差异只归因于 cache payload |

这些方案形成的决策顺序是：先识别 K/V 的分布和误差传播，再选精度与量化轴；最后确认在线 append、scale 保存和 attention kernel 能否高效实现。不能只看论文的压缩倍数，也不能从 KIVI 的轴直接推导 FP8 的默认配置。

### 16.4.4 四组最小消融

至少比较：

1. BF16 K / BF16 V；
2. FP8 K / BF16 V；
3. BF16 K / FP8 V；
4. FP8 K / FP8 V。

每组在短聊天、长文档检索、代码、数字表格、工具历史和结构化输出上比较。若只有
FP8 K 造成 evidence recall 下降，可以保留 K 的高精度，而不是根据总平均分将 K/V
一起量化；若 V 对数字敏感，则回退 V 或只对敏感层回退。

## 16.5 KV Cache 是一个有生命周期的状态

### 16.5.1 从写入到回收

一个量化 KV page 可能经历：

~~~text
allocate
  -> append tokens
  -> attach scale metadata
  -> prefix hit / share
  -> decode read
  -> preempt / swap / migrate
  -> restore or recompute
  -> cancel / evict / free
~~~

每个阶段都必须保留 dtype、scale layout、logical position、model revision 和 owner
信息。只保存低精度 payload 而丢掉 scale，接收端可能得到数值上合法、语义上错误
的 cache；只复用 page 而忽略 position scheme，则可能把错误的历史位置送入 attention。

scale 是 payload 的解释条件，不是可随意覆盖的统计信息。假设某组 payload 中有
一个码值 `q`，其反量化值 $D(q)=10$；scale 为 0.1 时原值重构为 1。若新 token
到来后把整组 scale 改为 0.2，却不重新编码旧 payload，同一个 `q` 就会重构为 2。
因此一个量化 page 要么保持既有 scale，要么在改 scale 时重编码整组，要么把新 token
写入另一个独立 scale group。调度器、prefix share 和迁移协议都要遵守这条不变量。

### 16.5.2 Prefix cache 的版本和权限

prefix cache 命中时，复用的不只是 token id，还包括已经计算出的状态。cache key
至少应考虑：

~~~text
model_revision + template_hash + position_scheme
 + dtype + scale_revision + adapter + tenant_namespace
~~~

如果 BF16 请求命中 FP8 page，或旧模板命中新模板的 cache，服务可能不报错，却在
attention 中使用了不同的数值和位置语义。若 prefix 中包含租户私有文档，跨租户
共享更会造成数据泄露。因此 cache hit 不能绕过权限和版本检查。

### 16.5.3 抢占、swap 和重算

显存不足时，runtime 可能把低优先级请求的 KV swap 到 CPU/远端内存，或者释放后
重算 prefill。FP8 减少 GPU payload，却不会消除 swap 的网络/PCIe 带宽；量化 page
如果迁移前后 scale 和 layout 不一致，恢复结果会错误。

需要分别测：

- 正常 decode 的 TPOT；
- swap out/in 的传输时间；
- 重算的 prefill 时间；
- 恢复后的 logits 或任务一致性；
- 抢占请求与短请求的公平性。

只有在 OOM 减少和整体任务成本改善时，才算真正从量化中受益。

### 16.5.4 Speculative decoding 的临时 KV

draft model 可能产生临时 token 和对应 K/V。验证通过时，部分状态并入主路径；
验证拒绝时，临时 page、scale 和引用计数必须一起释放。否则服务可能出现隐性
显存泄漏，或者把 rejected token 的状态错误地保留在 target cache 中。

因此 speculative 路径的 trace 需要记录 proposed/accepted token、临时 KV bytes、
释放情况和回退原因，不能只记录最终 output tokens/s。

### 16.5.5 用一条合成 page 轨迹核对量化状态

把 A 已写出的前缀和 B 对它的复用放进同一条轨迹。表中的 page 内容、scale 和
token 范围必须一起追踪；具体 runtime 可以把分配、量化和调度职责放在不同组件，
但组件交接时要遵守同一份状态契约。

| 事件 | 状态变化 | 必须守住的规则 |
| --- | --- | --- |
| A 写完前缀 | 生成只读的 FP8 page，保存 payload、scale、格式和 token 范围 | page 的数值由 payload 与 scale 一起解释 |
| B 命中前缀 | B 复用 A 的 page，并增加引用计数 | 模型、模板、位置方案、dtype、scale revision 和租户权限都要匹配 |
| A 继续追加 | 末尾 scale group 尚未闭合，新 token 可能改变该组 scale | 固定 scale、重编码整组或另开 group；若 page 已共享，改写前先 copy-on-write |
| B 取消 | B 释放自己的引用 | A 仍在使用时不能回收 page 或 scale |
| A 被抢占并恢复 | page 在 GPU 与其他存储间迁移 | 同时传 payload、scale 轴/形状、格式、token 范围和 schema；不兼容时显式转换或重算 |
| speculative token 被拒绝 | draft 产生的临时 page 被撤销 | 临时 payload 与 scale 一起撤销，不能留下孤立的 scale group |

为什么不能只改 scale？假设旧值 4 用 $s=4/448$ 编码成最大码 448；新 token 的值是
8，若把整组 scale 改为 $8/448$，旧码 448 也会被解读为 8，原值就被悄悄翻倍。
所以要么固定旧 scale，要么重编码整组；page 已共享时，先 copy-on-write 再改写。

排障时可用 `page_id + cache_schema_version + scale_revision + logical_token_range`
串起创建、追加、共享、迁移、恢复和释放事件。迁移校验分两步：先对 payload 与
metadata 一起算 hash，检查传输字节是否完整；再用固定反量化 probe 和相同 decode
kernel 比较数值或 logits。hash 相同只能证明字节没变，不能证明接收端用正确格式解释；
两类检查一起做，才容易区分传输损坏与解释路径不一致。分页与池容量由第 3 章主讲，
这里关注量化状态在页生命周期中的含义。

## 16.6 FP8 KV 与分页 allocator 的协作

### 16.6.1 分页解决位置，FP8 解决字节数

PagedAttention 或类似分页 allocator 把逻辑序列映射到物理 page，主要解决动态
KV 的碎片和按需分配；FP8 KV 改变每个 page 中 payload 的字节数，主要减少状态
存储和读取量。二者可以协作，但解决的是不同问题。

如果 page 很小，scale 和 page metadata 占比提高；如果 page 很大，异常值和不同
请求的动态范围更难局部适配。page table、scale layout 和 kernel 需要共同设计，
不能先独立选择一个 page size，再假定量化可无代价叠加。

### 16.6.2 page metadata 的最低内容

一个可迁移的量化 page 至少应携带：

~~~text
request_or_prefix_owner
logical_token_range
layer_head_layout
dtype
fp8_variant
scale_axis_and_shape
scale_revision
rounding_and_saturation_mode
model_revision
position_scheme
attention_compute_dtype
accumulation_dtype
reference_count
~~~

`reference_count` 对 prefix sharing 很重要；共享 page 被多个请求引用时，单个请求
取消不能直接释放它。租户 namespace 则决定公共前缀和私有前缀是否可以共享。

这些字段可以按三类不变量复核：`model_revision`、`position_scheme` 和
`logical_token_range` 定义状态对应的语义历史；dtype、FP8 variant、scale 轴/形状、
rounding 和 saturation 定义数值解释；owner、租户 namespace 和引用计数定义谁有权
读取、追加或释放。迁移到另一 worker 时，接收方需要同时接受三类字段；只验证 payload
长度相同并不足够。若接收方不支持 scale layout 或 cache schema，应拒收这页并走显式
转换/重算路径，而不是默默套用本地默认值。

`model_revision`、`scale_revision` 与 `cache_schema_version` 也不能混为一个版本号：
模型 revision 标识产生 K/V 的模型参数，scale revision 标识数值映射及其校准来源，
schema version 标识 page 如何序列化和读取。即使模型权重未变，只要 scale 文件、
转换舍入或 page layout 改了，已有 payload 也可能不再兼容。发布系统可以把配置和
scale 文件做 hash 放进 manifest，以便跨 worker 对照；hash 只能识别内容是否相同，
不能证明目标 kernel 对该内容的解释正确。

### 16.6.3 线上症状如何定位

如果显存下降但逐 token 延迟（TPOT）没改善，检查 dequant、scale load、attention kernel 和通信；
如果单请求通过而高并发失败，检查 page 分配、batch reorder、抢占恢复和引用计数；
如果只有 cache hit 请求出错，检查 prefix key、dtype、scale revision 和 position；
如果长上下文质量下降，做只量化 K/V 的消融并按层/head定位，同时确认 attention
backend 的累加精度、softmax rescaling 和长上下文的累加误差；precision bug 不能
只用“FP8 误差”归因。

实际定位时应先把观察条件固定下来：同一模型 revision、输入 token、position scheme、
attention backend、batch 和采样设置，分别走 BF16 baseline 与 FP8 候选路径。第一轮
核对 `kv_bytes_per_token`、scale 的分布和饱和比例，确认预期格式真的生效；第二轮
逐层比较 K/V 反量化误差、attention score 与最终 logits；第三轮才引入并发、prefix
命中、swap 和抢占。如果关闭量化后问题仍在，优先检查位置、模型权重或 kernel；若
只在迁移恢复后出现，再沿 page revision 和 scale layout 查状态一致性。每次对照都要
保留 workload 分桶和失败样本，否则不同长度或不同 cache-hit 比例会掩盖根因。

这样排查比直接说“FP8 精度不够”更有效，因为很多线上错误来自状态生命周期或
版本错配，而不是 payload 本身。

## 16.7 容量收益和产品策略

### 16.7.1 一个数量级例子

设 $L=64$、$H_{\mathrm{kv}}=8$、$D_{h}=128$、$B=1$、$T=131072$。BF16 的理想 KV 约为
32 GiB，FP8 payload 约为 16 GiB；如果 scale、metadata 和对齐额外占 8%，候选
约为 17.28 GiB。它可以使一个 GPU 多容纳请求，或在相同并发下保留更长上下文。

可把这笔差额手算成两个不同的决策量。单条 128K 请求由 32 GiB 降至 17.28 GiB，
节省 $32-17.28=14.72 \mathrm{GiB}$，相对减少 $14.72/32=46\%$；同一 KV pool 的理论
请求容量比例则是 $32/17.28\approx 1.85$，不是两倍。再假设可供 KV 使用的池恰有 40 GiB、
请求长度都为 32,768 token：BF16 每请求 8 GiB，最多容纳 $\left\lfloor 40/8 \right\rfloor=5$ 条；
FP8 payload 加 8% 后每条 4.32 GiB，最多容纳 $\left\lfloor 40/4.32 \right\rfloor=9$ 条。这里的
5 和 9 是均匀长度、没有额外 page 尾槽和并发 workspace 的理论整数上界，不能直接
当成线上 batch size；实际需再按第 3 章的池分配和长度分布校正。

这只是容量层面的结果。若 FP8 让长上下文 citation support 从 0.70 降到 0.45，
审计问答不能启用它；若普通聊天从 0.98 降到 0.975，且满足质量底线，路由器可能
允许普通聊天使用 FP8、审计任务使用 BF16。这里的 0.70、0.45、0.98 和 0.975 都是
虚构的门限演示值，不是论文或生产测量；真实切换必须使用带误差区间的任务切片。

### 16.7.2 按任务路由，而不是全流量切换

可以先提出一组按长度、风险和任务类型分流的候选规则，再用自己的回放确认：

| 任务 | 起始候选 | 检查理由 |
| --- | --- | --- |
| 短聊天 | FP8 | 状态短，容量和并发收益明显 |
| 普通 RAG | FP8/混合 | 需要用引用回归集确认 |
| 数字审计 | BF16 或高精度 K | 排序和数字细节敏感 |
| 工具 Agent | 混合 | 工具历史和状态字段需要保护 |
| 超长文档 | FP8 试验池 | 需要长位置分桶和回退 |

这张表是实验起点，不是跨模型的推荐配置；实际默认值应由质量门限、runtime 支持和
目标请求分布决定。

路由条件要进入 trace。否则同一个模型 id 下，质量和延迟差异来自 dtype、任务、
回退还是缓存命中就无法解释。

路由规则应把“资格判断”和“结果回退”分开：上下文长度、任务风险和模型/backend
能力先决定候选请求是否可以进入 FP8 pool；运行时再用饱和、OOM、错误率和质量抽样
观察候选是否仍在门限内。第一层是静态准入，第二层是灰度中的动态回退，两层都要留下
原因码。若任务类别缺失或 trace 中没有 cache dtype，就不应把它默认为低风险流量；
可以让它走 BF16 保底路径，直到具备足够的分类和质量证据。

### 16.7.3 单成功任务成本

拿两条候选路径作一个简化账本。假设 BF16 每次尝试的服务加验证成本是 0.20 个
成本单位，成功率为 0.96；FP8 因显存压力下降，每次尝试成本降到 0.18，但质量
门禁使成功率只有 0.80。若失败后按同一策略独立重试，BF16 的单成功任务成本约为
$0.20/0.96=0.208$，FP8 约为 $0.18/0.80=0.225$。虽然 FP8 单次便宜，完成一项
成功任务反而更贵。这些数是教学假设，用来提醒读者把质量结果放进容量账。

一般地，若一次尝试的服务成本和验证成本分别为 $C_{\mathrm{serve}}$、
$C_{\mathrm{verify}}$，一次尝试成功概率为 $p$，且失败后按相同策略独立重试，
期望成本可写成：

~~~math
C_{\mathrm{success}}
=
\frac{C_{\mathrm{serve}}+C_{\mathrm{verify}}}{p}
~~~

这里的 $p$ 必须来自明确的任务切片、重试上限和停止条件。若失败后会改用更大模型、
人工复核，或产生额外固定费用，应单独把这些分支的成本和概率计入，不能把额外项
忽略，也不能把已经按期望计算的重试费用再除一次。生产账本应保留尝试次数分布、
成功率、fallback 和人工处置，并用实际成功任务数校准这个近似。

## 16.8 长上下文和 FP8 KV 的评估

### 16.8.1 短文本通过不代表长上下文通过

长上下文会让更多低精度历史状态参与后续 attention，局部误差也可能经层间计算影响
下游；退化不一定随 token 数线性累积。评测至少需要按长度分桶，例如短、中、长和
接近服务上限的输入；每个桶再分 cache hit/miss、短输出/长输出和 batch。

长上下文任务应测：

- 远距离证据召回：模型是否找回靠近上下文远端的关键信息；
- 引用是否支持结论，以及是否出现缺少证据支撑的主张；
- 多轮工具历史是否完整；
- 代码和数字 token 是否保真；
- logits 漂移、格式合法率和拒答；
- TTFT、TPOT、P95/P99、OOM、抢占和恢复。

### 16.8.2 不只测最终文本

最终文本可能看起来流畅，却引用了错误的段落。可以在固定请求上保存 BF16 baseline
和 FP8 候选路径的中间诊断：K/V 反量化误差、attention score 差异、关键位置
的 top attention、最终 logits（输出层给各 token 的原始分数）差异和任务结果。中间诊断用于定位，最终任务指标
用于决定是否采用，二者不能互相代替。

回放时应尽量使用配对样本：同一请求、模板、模型 revision、生成参数和随机种子先跑
BF16，再跑 FP8，记录逐请求差值及失败类别；否则输入难度不同会伪装成量化效果。质量
门限要同时有绝对底线和相对 BF16 的允许退化量，并对引用、数字、代码、工具参数等
高风险切片单独设门禁。总体均分可以作为汇总指标，但不能抵消一个高风险切片触碰硬
失败线；每个比例必须连同分子、分母和未完成/拒答样本的处理规则报告。

性能分位数也应从请求级样本计算：不能把短、中、长桶各自的 P95 再做简单平均，
因为桶大小、到达率和 cache hit 率不同。应保存原始请求级 TTFT/TPOT 与任务类别，
再按生产目标流量重建总体分位数，并同时报告各桶分位数。这样既能看全局 SLO，也能
防止多数短聊天把少量但关键的超长审计请求退化掩盖掉。

### 16.8.3 K/V 消融和敏感层

四组 K/V 消融可以发现错误方向：

1. BF16 K / BF16 V：高精度基线；
2. FP8 K / BF16 V：观察 attention 排序敏感性；
3. BF16 K / FP8 V：观察聚合内容敏感性；
4. FP8 K / FP8 V：观察完整候选路径。

如果只有少数层或 head 对长程引用敏感，可以保留这些层的高精度，或者为高风险
任务使用不同 KV pool。混合精度复杂度会增加，但可能比全模型 BF16 更省资源、比
全模型 FP8 更稳。

### 16.8.4 一次真实 serving 验证揭示的精度与速度边界

2026 年 4 月，vLLM 团队发布了 Hopper/H100 与 Blackwell/B200 上的 FP8 KV/attention
验证报告。它特别有价值的地方是同时记录失败原因、kernel 修复和 workload 取舍。
但要读清实验对象：报告的 `--kv-cache-dtype fp8` 路径在 FlashAttention 3 上还会把
QK 与 score-value 运算放到 FP8 域；报告的质量评测使用 per-tensor、未校准
scale=1.0，因此它不是“只改变 KV 存储、其它计算完全不变”的单因素对照，也不是
已校准 scale 的质量保证。所有数值都绑定报告里的模型、backend、硬件和对应版本。
[报告](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)

报告使用的逐 token 间隔（ITL）是相邻两个输出 token 之间的时间。它把 ITL 拟合成
“固定开销 + 上下文长度 × 斜率”：斜率表示每多一个历史 token，decode 延迟大约
增加多少；固定开销则包括与上下文长度无关的部分。不同 runtime 的 TPOT 口径可能
不同，比较前要核对定义；ITL 拟合也不等于整条请求的端到端延迟。

| 报告中的问题 | 固定条件与观测 | 它说明什么 |
| --- | --- | --- |
| 128K 检索准确率骤降 | Llama-3.1-8B、H100、FlashAttention 3 的 Needle-in-a-Haystack case：BF16 91%，原 FP8 路径 13%；团队追到长上下文的 value 加权求和中累加精度不足。加入 two-level accumulation，把部分和写入真正的 FP32 register 后恢复到 89% | FP8 出错不一定是 E4M3/KV 失真；QK/PV 累加、softmax 和长归约都属于数值路径。two-level accumulation 有额外寄存器成本，不能只看精度修复 |
| 单请求 decode 何时变快 | Llama-3.1-8B、H100、单请求：ITL 随输入长度的拟合斜率由 $4.37\times 10^-5$ 降到 $2.37\times 10^-5 \mathrm{ms}/\mathrm{token}$，intercept 从 6.44 ms 变为 6.58 ms，拟合 break-even 约 7,010 tokens | 降低每个历史 token 的读/算成本不代表短上下文立刻更快；固定转换开销会形成长度门槛 |
| 混合 attention 的滑窗层是否都量化 | gpt-oss-20b、H100：旧 v0.10.2 FP8 ITL slope 为 BF16 的 96%、break-even 741,565 tokens；修复后的 v0.19.1 全 FP8 为 80%、跳过 128-token sliding-window 层后为 71%，对应 break-even 22,109 与 7,659 tokens | bounded window 的字节收益会饱和，量化/反量化成本却仍在；按层跳过有时比全模型统一 dtype 更合理 |
| decode 快是否代表整条请求都快 | Gemma-4-E2B、H100、`head_dim=256`：FP8 ITL slope 为 BF16 的 68%，但长输入 TTFT 拟合二次项约增至 1.6×，与 two-level accumulation 的寄存器压力相关 | prefill 与 decode 的瓶颈不同；必须分别测 TTFT 与 ITL，不能拿 decode 斜率代替端到端 latency |

可以从报告中手算一个 decode break-even，而不把“斜率更低”误读成“任何长度都更快”。
报告对 Llama-3.1-8B、H100 的单请求拟合给出 BF16 的 $\mathrm{ITL}=6.44+4.37\times 10^-5T$
毫秒，FP8 的 $\mathrm{ITL}=6.58+2.37\times 10^-5T$ 毫秒，`T` 是输入上下文 token 数。令两者
相等，得到：

~~~math
T_{\mathrm{break-even}}
=\frac{6.58-6.44}{(4.37-2.37)\times10^{-5}}
\approx 7000\ \mathrm{tokens}
~~~

因此低上下文时，FP8 多出的约 0.14 ms 固定开销可能尚未被较低斜率抵消；超过约
7K token 后，拟合的 ITL 才交叉。报告表按未舍入拟合系数报告约 7,010 token，手算
得到 7,000 是因为正文显示的系数已四舍五入。这个交点只针对该模型、H100、FA3
实现和并发 1 的拟合，不是请求总延迟、SLO 或其它 backend 的阈值。

在另一个并发 8、150 个请求、每个约 20k 输入和 2k 输出的 Llama-3.1-8B 测试中，
报告的输出吞吐从 450.3 增至 517.5 token/s（+14.9%），median ITL 从 15.18 ms
降至 12.93 ms。它说明同一硬件预算内的 cache 容量增加还可能让 scheduler 放入更多
请求；这个比例不能与上表单请求的 ITL slope 混成一个指标。

所以 FP8 发布矩阵至少要分开记录 cache payload bytes/token、attention compute dtype、
累加路径、prefill TTFT、decode ITL slope、并发吞吐、break-even context 和任务质量。
模型包含局部滑窗层或使用大 head dimension 时，还应实测按层跳过、不同 backend 和
两级累加配置的组合。

这些量不能用一个“快了多少”合并：payload bytes/token 和 OOM 衡量容量；ITL slope
衡量每个历史 token 加入 decode 后的边际代价；固定 intercept 决定短上下文是否能
收回转换开销；TTFT 还包括 prefill 的计算和调度；并发吞吐则同时受 batch 填充、请求
长度分布和 scheduler admission 影响。报告中 Llama 的单请求 ITL slope 降到 BF16 的
54%，但并发 8 的 output throughput 增幅为 14.9%；这两个数没有矛盾，它们的指标、
并发条件和受限资源不同。发布时需要同时保留这些口径，才能知道收益来自更低的单步
读取成本、增加的驻留并发，还是 workload 恰好更适合候选路径。

### 16.8.5 FP4 KV：有实现和新论文，仍属实验路线

截至 2026-11-26，SGLang 文档仍将 FP4 KV 标为实验功能。当前公开的两种 E2M1
recipe 是：`nvfp4` 用 16 个值组成 block，保存 E4M3 block scale 和 per-tensor
global scale；`fp4_mx_block16` 是 block size 为 16 的兼容 recipe，不等于 OCP
MXFP4 的 block size 32。格式名字相似，scale 布局和 kernel 路径仍要分别核对。
[SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)
（访问于 2026-11-26）

工程师可以先问三个很具体的问题：目标 GPU 走哪条 attention backend？反量化是否与
attention 融合？当前 page size、head dimension 和缓存迁移功能能否与这条路径组合？
SGLang 当前文档说明，SM100 native NVFP4 prefill 要求 page size 可被 4 整除、
head dimension 可被 64 整除；该 native 路径不支持 PD disaggregation、hierarchical
KV cache 和 LMCache。SM120 XQA 则有独立的线性 scale layout，并使用 BF16 query/
output 路径。若量化数据必须先解包，再由不支持 FP4 的 attention kernel 读取，吞吐
可能明显变差；“服务能启动”不能替代对实际 kernel dispatch 的确认。

文档还指出，SGLang 当前 FP8 KV 仅公开 per-tensor scale；scale 可来自 checkpoint
或 JSON，缺失时默认 1.0，可能影响准确率。它与 vLLM 当前文档的 per-head 路径不是
同一组接口能力，不能从一种 runtime 的选项推断另一种 runtime 也支持。vLLM 当前
文档允许跳过指定层或某类 attention layer 的 KV 量化；per-attention-head scale
则仍限于 FlashAttention backend，并要求 llm-compressor 校准路径。
[vLLM Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)

SGLang 页面收录的初步结果也说明平均分可能遮住高难度任务回退：GPT-OSS-120B 在
GSM8K 上 BF16/FP8/FP4 分别为 0.9161/0.9163/0.9152，但 AIME25 为
0.7533/0.7667/0.3533，GPQA Diamond 为 0.5081/0.5434/0.3202。较大的
Qwen3-235B-A22B 在部分数据集上退化较小，例如 GSM8K 接近，但 AIME25 的 FP4
仍从 0.7733 降到 0.6000。分数绑定文档引用的 PR、模型、数据集和实现配置，不能
外推成跨模型结论；它们提示我们至少要把高难度推理与常规问答分开验收。

近期论文展示了更紧密的格式与 attention 联合设计，但目前仍应视为候选实验。NVFP4-MLA
研究 MLA 场景下的 FP4 cache 与 attention；BitDecoding-FP4 研究 native FP4 KV
decode；AscMLA 则探索 K/V 非对称 scale 和 scale 传输流水。三者报告的质量、缓存
占用和速度收益分别绑定论文实现、模型、硬件及测试负载，不代表通用 serving runtime
已经具备相同能力。[NVFP4-MLA](https://arxiv.org/abs/2611.18972)（2026-11-13，
arXiv v1），[BitDecoding-FP4](https://arxiv.org/abs/2611.09825)（2026-11-06，
arXiv v1），[AscMLA](https://arxiv.org/abs/2611.26106)（2026-11-19，arXiv v1）。

2026 年 12 月一篇中文转载概述提到了 LMSYS Org 对 SGLang NVFP4 KV 的实验结果，可作为“实验路线”的近期观察：按该文描述，NVFP4 每 16 个值使用 8 字节打包数据和 1 字节块 scale，占 FP8 存储约 56%；在核内即时反量化的实现下，等并发 decode 吞吐提升约 26%—30%，等容量下 32K/160K/1M 的并发约从 44/10/1 升到 70/15/2，decode 吞吐提升约 37%—78%，而 prefill 基本无增益、等并发 TTFT 还略增约 0.20%—0.40%；文中还报告小模型 Qwen3.8-27B 在 GPQA-Diamond 和 SWE-bench Verified 上出现约 1 个百分点的下降，并明确支持仍限于部分 Blackwell 架构、GQA/Sparse MLA 等实验条件。这些数字来自二手转录且缺少可独立复现的实验包，只能作为候选线索；它提醒我们容量、decode 带宽和 prefill 计算是三本不同的账，实验前仍需按目标硬件、模型和任务集自行验收。（[LMSYS Org 文章中文转载](https://xhh.club/e/wMLhUIuzwaipYibruv51n)，访问于 2026-12-24；二手摘要，非独立复现）

因此，FP4 试验要先验证目标硬件、格式、page 形状和融合 kernel 的组合，再比较容量、
prefill/ITL、端到端延迟、长上下文检索、高难度任务质量、崩溃/回退和单位成功任务
成本。目标 runtime 明确支持所需组合且同一验收集通过质量门槛后，再考虑灰度；只在
论文里出现的 kernel 或仍受功能限制的实验接口，先放进候选清单。

## 16.9 量化 cache 的 manifest、灰度和回滚

### 16.9.1 manifest 字段

一个可复现的 FP8 KV artifact 至少应保存：

~~~text
model_revision
tokenizer_revision
template_hash
position_scheme
kv_dtype
k_dtype / v_dtype
fp8_variant            e4m3 / e5m2 / platform-specific variant
scale_scheme
scale_dtype
scale_axis_and_shape
scale_revision
rounding_mode
saturation_mode
attention_compute_dtype
accumulation_dtype
page_size
page_layout
kernel_revision
engine_revision
tested_hardware
calibration_revision
calibration_data_revision
fallback_policy
cache_schema_version
~~~

其中 `cache_schema_version` 不能省略。旧 page 是否可迁移，取决于 dtype、scale、
layout、position 和模型 revision 是否全部兼容。

阅读 manifest 时可以按问题分组，而不是把它当成一串配置键。`model_revision`、
`tokenizer_revision`、模板和 position scheme 回答“这些状态属于哪段语义历史”；
`kv_dtype`、FP8 variant、scale 轴/形状、舍入与饱和模式回答“字节怎样还原成数值”；
page layout、attention compute/accumulation dtype、kernel 和 engine revision 回答
“谁会读取它、用什么算”；calibration data 和 tested hardware 则说明质量证据适用于
什么输入和机器。`fallback_policy` 规定指标不达标后的去向。发布差异应先按这些组
做兼容判断，再决定是复用、转换还是排空；仅有相同的 `kv_dtype=fp8` 并不足以证明
两个 cache schema 可以互换。

可以用这些字段构造 cache artifact identity：把模型/模板/位置语义、K/V dtype 和
scale revision、page schema、attention/kernel 与 engine revision 组合成一个可追踪
标识。两个 worker 只有在双方声明的字段兼容时才共享同一个 pool；若只是模型名相同，
但一个用 E4M3 per-tensor scale、另一个用 per-head scale，prefix key 就不能把它们
视作同一份状态。manifest 也应记录字段未知或由 runtime 默认推导的情况，避免把
“没有写”误读为“默认值一致”。

### 16.9.2 灰度证据

离线 replay 可以控制输入和 baseline；shadow 可以观察真实长度、cache hit 和
租户分布；canary 才能测到真实连接、取消、page 回收和流式体验。三者都需要比较
BF16 baseline 与 FP8 候选路径，并保留失败样本。

发布时可以先让低风险短聊天进入 FP8，再逐步扩大到普通 RAG；数字审计、关键工具
和超长任务暂时留在 BF16，直到各自切片通过。灰度条件应包括质量、安全、P99、
OOM、fallback 和成本，不能只看显存下降。

每一阶段回答的问题不同：离线 replay 证明固定样本上的任务质量和格式行为；shadow
验证线上请求长度、cache hit、租户和模型版本分布，但不让候选结果直接服务用户；
小比例 canary 再验证真实 admission、取消、swap、流式和尾延迟。进入下一阶段前，
要检查分母是否足够覆盖目标切片、失败样本是否可重现、回退动作是否成功执行。仅有
平均 accuracy 不足以证明超长请求或共享前缀路径安全。

灰度时要让每条请求携带 `artifact_id`、cache dtype、scale revision、backend、长度桶
和回退原因，这样才能把观测值归到正确候选。控制组与候选组使用稳定分流，质量比较
保持逐请求配对；出现质量硬门槛失败、OOM 激增、P99 超预算或回退链路失效时，先停止
新的 FP8 admission，再排空或重算已有 FP8 pages，最后将新请求恢复到 BF16。不要让
一个请求在同一条可变 page 上跨 scale revision 写入；否则灰度的“两个配置”会在
cache 内部混成第三种配置，结果无法解释。

### 16.9.3 回滚和排空

回滚不只是把一个配置值改回 BF16。旧 FP8 page 可能仍在共享池、swap 层或 worker
之间；scale、prefix hash、stream usage 和 allocator 统计也需要处理。稳妥的路径
是停止新 FP8 分配，等待或取消旧请求，排空/重算不兼容 page，再恢复 BF16 pool。

对于无副作用聊天，重算通常比跨版本迁移 KV 简单；对于长 Agent，必须优先保存
工作流状态和外部工具状态，不能把 KV 当成唯一的任务状态。

回退时可以按兼容性把状态分成三类：模型/模板/位置语义、格式、scale、owner 和
schema 全部匹配时才允许直接复用；语义兼容但数值表示变化时，显式反量化后在独占
状态中重编码，并为转换结果单独验收；模型语义或位置方案变化、或无法确认 source
metadata 时，排空并重算。
这三类决定需要在发布前写入迁移表，不能等到线上 worker 重启后才临时猜测。执行
回滚时还要记录 FP8 请求数、被排空 pages、重算 token、取消和恢复失败数，以确认
新分配已停止、旧状态已收敛。

发布前还应演练两种反例：让新 worker 收到一个 scale revision 不兼容的旧 page，确认
它会拒绝复用并进入转换或重算；再人为触发 canary 硬门槛，确认新 FP8 请求停止进入、
旧请求按策略完成或取消、外部 Agent 工作流仍可恢复。前一种检查 cache schema 的
兼容门，后一种检查控制面的回退动作；只验证部署配置能切回 BF16，并不能证明线上
page 和请求状态已经安全收敛。

下面的教学程序把这个发布流程中一个有限的 go/no-go 环节单独抽出：先估算容量账，
再对每个任务切片执行质量 floor，最后给出选择性回退动作。它不读取 manifest 或实际
trace，所以结果只说明决策顺序；线上控制器还需由 manifest identity 和观测数据填入
这些输入，并把动作写回发布 trace。

## 16.10 一个 FP8 KV 容量与质量诊断示例

这个 demo 只展示上线判断中的两笔账：按模型维度估算 KV payload，再逐个任务比较
候选质量分和最低门限。若数字审计未过线，就让这类请求继续使用 BF16。代码不实现
真实 FP8 编码或 GPU kernel；`8%` scale/metadata/对齐开销、任务分数和门限都是教学
假设，不是来源报告或生产数据。代码不需要额外 Python 依赖、模型权重或 CUDA。

输入是层数、活动序列数、token 数、KV head 数、head dimension 和每元素字节数；输出
是 BF16/FP8 GiB 估算、显存减少比例、未过线的任务、回退动作和决策。这里的 `batch=1`
表示先算一条 128K 请求的逻辑状态，不代表服务池的实际并发。

**代码状态：静态审阅，未运行（2026-11-26）。**

~~~python
def kv_gib(layers, batch, tokens, kv_heads, head_dim, bytes_per_value):
    values = 2 * layers * batch * tokens * kv_heads * head_dim
    return values * bytes_per_value / (1024 ** 3)


layers = 64
batch = 1
tokens = 131072
kv_heads = 8
head_dim = 128

bf16_gib = kv_gib(layers, batch, tokens, kv_heads, head_dim, 2)
fp8_gib = kv_gib(layers, batch, tokens, kv_heads, head_dim, 1) * 1.08

tasks = {
    # Synthetic values demonstrate a release gate; they are not benchmark results.
    "chat": (0.975, 0.970),
    "audit": (0.890, 0.950),
}
quality_failures = [
    name for name, (score, floor) in tasks.items() if score < floor
]
actions = [f"keep_bf16_for:{name}" for name in quality_failures]
if fp8_gib >= bf16_gib:
    actions.append("inspect_scale_and_kernel")
decision = "selective_enablement" if actions else "expand_fp8_cohort"
report = {
    "bf16_gib": round(bf16_gib, 2),
    "fp8_gib_with_overhead": round(fp8_gib, 2),
    "memory_saving_rate": round(1 - fp8_gib / bf16_gib, 3),
    "quality_failures": quality_failures,
    "actions": actions,
    "decision": decision,
}
print(report)
~~~

按下列合成输入手算，预期输出如下（未执行）：

~~~text
{'bf16_gib': 32.0,
 'fp8_gib_with_overhead': 17.28,
 'memory_saving_rate': 0.46,
 'quality_failures': ['audit'],
 'actions': ['keep_bf16_for:audit'],
 'decision': 'selective_enablement'}
~~~

先复核容量：每 token 的 BF16 状态是 $2\times 64\times 8\times 128\times 2=262,144$ 字节，乘
131,072 token 得 32 GiB；FP8 的 payload 减半为 16 GiB，再乘 $1+0.08$ 得
17.28 GiB。节省率是 $(32-17.28)/32=0.46$。再逐项对质量分：chat 的
$0.975\geq 0.970$，通过；audit 的 $0.890\lt 0.950$，未通过。因此 `quality_failures`
只含 audit，`actions` 只保留 audit 的 BF16 回退，最终是 `selective_enablement`。
代码先把 K 与 V 两份状态、所有层、活动请求、token 和维度相乘，再分别代入 BF16
的 2 bytes 与 FP8 的 1 byte；`1.08` 把教学用的额外开销加回去。随后列表推导式逐项
比较任务分数和门限，未通过的任务被放进 `quality_failures`，并各自生成 BF16 回退动作。
这样容量收益不会抵消某个高风险任务的失败。

尤其是 `1.08` 只是乘在 FP8 payload 上的合成比例，并没有从某种 page size
或 scale layout 推导出来。真实账本应从目标 runtime 读出 K、V、scale、page padding
与池预留的实际 bytes，再按相同的分母计算；质量分也必须来自固定模型和任务的回放，
不能沿用例子中的 0.975 与 0.890。参数换成真实值之前，这段程序只能说明门禁如何
分支，不能替目标系统作 go/no-go 决定。

这个结果说明 FP8 的容量收益可以成立，但不应因为普通聊天通过就把数字审计任务
一起切过去。更细的系统还要加入 K/V 分开消融、长上下文位置分桶、cache 生命周期、
fallback 比例和真实 GPU kernel；教学程序只负责把“容量信号”和“质量信号”分开。

## 16.11 常见误区与排查路径

### 16.11.1 误区：FP8 KV 只要占一半显存

payload 理论上从 2 字节降到 1 字节，但 scale、metadata、page、对齐、workspace、
通信和 allocator 仍然存在。应比较实际 `kv_bytes_per_token`、峰值显存和并发，而
不是只做位宽除法。scale 与 metadata 的差异账见第 2.3 节，容量例见第 7.1 节。

### 16.11.2 误区：K 和 V 使用同一个 scale 最简单

K 和 V 使用同一个 scale 可能实现简单，但不一定质量可接受。K 的误差会进入 query-key 点积并经过 softmax 放大为 attention 权重分布变化，V 的误差则进入加权求和后的内容表示；两者对层、head、channel 的离群值和动态范围也不同，同一 scale 容易让一方的误差被另一方的极值拉宽。合理做法是先做 K-only、V-only 和 K/V 同时量化，比较 attention 分布、长上下文任务和困惑度；再按层/head/channel 决定 scale 粒度。是否共享 scale 要由目标模型和任务实测决定，不能由实现方便决定。

### 16.11.3 误区：离线困惑度没变，所以线上安全

离线困惑度只衡量语言建模的平均预测概率，不能证明线上引用、工具参数、长上下文检索、分页索引、取消释放和跨租户隔离安全。KV 量化可能改变长距离依赖和特定事实召回，却几乎不影响平均 PPL；页面或 prefix 的复用也可能在长度变化时才暴露错位。上线评估必须用目标任务的独立样本，分别看短文本、长上下文、代码/JSON、多语言和高风险切片，同时验证 cache 生命周期（分配、释放、抢占、取消）与权限隔离；PPL 只能作为低成本回归信号的一部分。

### 16.11.4 误区：FP8 一定比 BF16 更快

FP8 只是读写的数值格式，是否更快取决于 kernel 是否融合了反量化、是否受带宽还是计算限制、scale 加载与 page 布局是否高效，以及模型 shape、batch、硬件是否支持。预填充可能是计算受限，改成 FP8 KV 收益有限甚至因转换略增；解码在长上下文时是带宽受限，若融合 kernel 能直接从 FP8 cache 读取并在寄存器内计算，才可能减少读取量。若 runtime 先解压成 BF16 再调用普通 attention，或频繁 fallback，端到端 TPOT 可能不变甚至变差；必须观察实际 kernel 和慢路径比例。

### 16.11.5 误区：旧 KV 可以直接迁移到新量化版本

旧 KV Cache 绑定模型版本、dtype、per-layer/head scale、page 布局、position 信息和 prefix 权限。把 BF16 cache 或不同 scale/版本产生的 cache 直接迁移到 FP8 路径，可能维度看似兼容但数值分布、scale 对应或 page 元数据错误，产生静默质量退化；prefix cache 还可能违反租户隔离。没有明确兼容性证明和校验时，应排空旧请求、丢弃旧 cache、按新版本重新计算，并对灰度实例做前后质量回放。即使文件版本相同，也应在 manifest 中记录 cache schema、scale 配置和失效策略。

### 16.11.6 排查顺序

长上下文质量下降时，可以按以下顺序定位：

1. 确认 FP8 路径确实生效，检查实际 dtype、kernel 和 fallback。
2. 比较 scale 分布、饱和比例、page layout 和 cache bytes。
3. 做只量化 K、只量化 V 的消融。
4. 按 layer、head、长度、位置和任务桶定位。
5. 检查 prefix hit、page migration、preemption restore 和取消回收。
6. 再决定是修改 scale、保留敏感层高精度，还是对某类 workload 回退。

## 16.12 资料与证据边界

本章的公式用于解释容量和 scale 机制，不是任何具体 GPU 的性能保证。资料的用途
需要分层：

1. [OCP OFP8 v1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf)
   与[FP8 格式原论文](https://arxiv.org/abs/2209.05433)支持编码值、特殊值、舍入和
   scale 设计背景；格式规范不定义 KV runtime 的 scale 维护。
   [ROCm FP8 类型表](https://rocm.docs.amd.com/en/docs-7.2.3/reference/precision-support.html)
   和 [PyTorch dtype 表](https://docs.pytorch.org/docs/main/tensor_attributes.html)
   则显示 OCP/FNUZ 变体及对应 dtype 名称；实际兼容性仍需按设备和 kernel 核实。
2. [vLLM v0.32.0 Quantized KV Cache](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/)
   与访问于 2026-11-26 的 [vLLM 当前 Quantized KV Cache 文档](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)
   支持正文所述的 per-tensor/per-head、校准和跳层接口边界；动态文档必须对应到部署版本复核。
   访问于 2026-11-26 的 [LLM Compressor calibration recipe](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_kv_cache/)
   展示校准路径；[TensorRT-LLM FP8 guide](https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/fp8-quantization.html)
   则将 KV dtype 与模型量化分别配置。实际使用仍须锁定 release、backend 和硬件。
3. [vLLM 2026 FP8 KV/attention 验证报告](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)
   提供 H100/B200、FlashAttention/FlashInfer 上的故障归因和 workload 数据；其结果包含
   FP8 attention 计算，不能视作只换 KV payload 的纯对照。
4. [KIVI](https://arxiv.org/abs/2402.02750) 与 [KVQuant](https://arxiv.org/abs/2401.18079)
   用来比较 K/V 非对称分组、低比特码本、outlier 与流式写入；[PagedAttention](https://arxiv.org/abs/2309.06180)
   讨论分页管理，[KV Cache serving survey](https://arxiv.org/abs/2607.08057) 帮助
   区分压缩、迁移、调度与淘汰。它们的论文结果各自绑定模型、task 和实现。
5. [Transformer Engine 2.21.0 FP8 Current Scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)
   用来解释一般 tensor amax/scale/cast 与转换成本，不代表该训练库提供了本章所述的
   serving KV manager。[Hugging Face KV Cache 文档](https://huggingface.co/docs/transformers/en/kv_cache)
   是通用状态接口参考，不约束其他 runtime 的 page/scale layout。
6. 本章 Python demo 只计算教学账本与合成质量门禁，不实现 OCP FP8 cast、attention
   dequant kernel 或 GPU page allocator；其结果不代表 benchmark。
7. [SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)（访问于 2026-11-26）：核对 FP8 scale、FP4 recipe、实验状态和 backend 边界；当前文档给出 SM100 native NVFP4 的 page/head-dimension 条件、部分功能不兼容项及 SM120 XQA 的不同路径。其 FP8 E4M3 数值表与 OCP OFP8 v1.0 的最大有限值不同，正文保留差异并要求核实运行时 dtype。文档随 main 分支变化，部署时须锁定 commit。
8. [NVFP4-MLA](https://arxiv.org/abs/2611.18972)（arXiv v1，提交于 2026-11-13）：作者报告 MLA 的 FP4 KV 与 attention 联合设计及模型/硬件绑定的质量、压缩和速度结果；目前是预印本。
9. [BitDecoding-FP4](https://arxiv.org/abs/2611.09825)（arXiv v1，提交于 2026-11-06）：作者报告 native FP4 KV decoding 的算法与系统协同设计；吞吐和精度数字绑定 B300、Qwen3 变体和论文实现，不能当作一般 runtime 基线。
10. [AscMLA](https://arxiv.org/abs/2611.26106)（arXiv v1，提交于 2026-11-19）：作者研究 MLA 的 K/V 非对称 scale 与 scale 传输流水，并报告其特定模型、对照系统和负载下的缓存及吞吐结果；属于预印本实验，不代表通用 serving runtime 的能力。

延伸阅读：

1. [OCP OFP8 v1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf)：FP8 二进制格式和转换规则。
2. [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)：格式设计动机及不同数值格式的训练/推理研究。
3. [vLLM v0.32.0 Quantized KV Cache](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/)、[当前 Quantized KV Cache 文档](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) 与 [LLM Compressor KV calibration](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_kv_cache/)：核对版本化接口、当前跳层/per-head 限制和校准路径；动态文档使用时需固定实际 release。
4. [The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)：H100/FA3、B200/FlashInfer 的质量和速度验证及修复经过。
5. [TensorRT-LLM FP8 quantization](https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/fp8-quantization.html)：模型量化与 KV-cache dtype 的独立配置入口。
6. [Transformer Engine 2.21.0 FP8 Current Scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)：FP8 amax、scale 和 cast 流程示例。
7. [KIVI](https://arxiv.org/abs/2402.02750) 与 [KVQuant](https://arxiv.org/abs/2401.18079)：K/V 分组、通道 outlier 与超低 bit KV 量化对照。
8. [PagedAttention](https://arxiv.org/abs/2309.06180) 与 [System-Aware KV Cache Optimization survey](https://arxiv.org/abs/2607.08057)：分页、表示压缩、迁移、调度和淘汰的系统边界。
9. [Hugging Face KV Cache](https://huggingface.co/docs/transformers/en/kv_cache)：通用 KV cache 生命周期与接口参考。
10. [SmoothQuant](https://arxiv.org/abs/2211.10438)：相邻的 activation outlier 处理方法；不是 FP8 KV 的直接效果证据。
11. [SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)：当前 runtime 对低精度 KV 格式、backend 和精度注意事项的文档入口；FP4 仍标注为实验功能。
12. [NVFP4-MLA](https://arxiv.org/abs/2611.18972)、[BitDecoding-FP4](https://arxiv.org/abs/2611.09825) 与 [AscMLA](https://arxiv.org/abs/2611.26106)：FP4 KV 与 MLA/attention 协同设计的近期预印本，阅读时要保留作者报告与生产验证之间的证据边界。

## 16.13 本章小结

本章的工程基线是 FP8 KV：用更小的历史状态 payload 换取显存和调度空间，并可能降低
decode 读取流量；代价是数值误差、转换成本和状态生命周期进入 serving 主路径。

1. 先按“2 × 层数 × 活跃序列数 × 单条序列 token 数 × KV head 数 × head dimension × 每元素字节数”估算 KV 数量级；长短请求混跑时改用实际 token 总数，再把 scale、page、workspace、对齐和余量加入账本。
2. E4M3/E5M2 的指数/尾数和特殊值不同；OCP 格式不定义 scale 规则，实际精度由
   payload、scale 粒度、转换模式、attention compute 和 accumulation 一起决定。
3. K 误差会先改变 attention logits/权重，V 误差进入加权输出；KIVI、KVQuant 与
   serving runtime 展示了不同量化轴、bit 数、校准和 kernel 约束。
4. 共享 page 的 payload 必须和 scale revision 配对；prefix sharing、抢占、swap、迁移、
   speculative rollback 和取消回收都要保留 dtype、scale、position、page 和 model revision。
5. 短文本或困惑度通过不代表长上下文引用、数字、代码和工具任务没有退化；长
   上下文 attention 的累加路径也可能暴露 kernel 数值精度问题。
6. 报告容量、TTFT、ITL slope、break-even context、并发吞吐和任务质量；payload 减半
   不等于 TPOT 或单位成功成本减半。
7. 量化发布应支持按任务/层路由、敏感 KV 保留高精度和可观察 fallback，依据实测逐步
   扩大请求范围。
8. SGLang 当前将 FP4 KV 标为实验功能；新预印本提供了值得关注的设计，但仍需要
   在目标 runtime、硬件和业务验收集上复核，不能取代 FP8 工程基线。

当一个系统能说明“哪些请求使用 FP8、哪些请求保留 BF16、为什么这样分、发生异常
如何回退、旧 page 如何处理、质量和成本怎样证明”，FP8 KV 才真正从一个 dtype
选项变成可解释的工程设计。

面试时可以这样概括方案：先按真实模型结构和请求长度算出 KV 容量账，再核对 runtime
实际写入的格式、scale 和 attention kernel；用固定 workload 对比 BF16、K-only、
V-only 和 FP8，并分别看显存、长上下文质量、TTFT、ITL 与成功任务成本；最后只把
通过质量门槛的请求或层放入灰度池，同时保留可观测的 BF16 回退和旧 page 处理规则。

## 本章面试题

**Q1：为什么 KV 量化要单独研究？它与权重/激活量化有什么不同？**
回答要点：KV 是随请求上下文增长的动态状态，影响活跃并发、长上下文容量和 attention 读取；权重在启动时固定，激活是逐层临时值。KV 量化改变每 token 显存/带宽，但误差进入 query-key logits/softmax 和 V 加权聚合，生命周期还包括 page 分配、prefix 复用、抢占/swap、取消和 P/D 传输；还受分页对齐、scale metadata、kernel 和跨版本 cache 兼容约束。

**Q2：KV Cache 显存怎样计算？“FP8 省一半”为什么不等于容量翻倍？**
回答要点：full attention 约 2×层数×KV heads×head dim×每值字节×总上下文 token 数（GQA/MQA/MLA/滑窗按其结构）；每个请求长度不同需汇总活跃/可复用工作集。FP8 把 payload 从 2 字节降到 1 字节，但 scale/块元数据、page 对齐、workspace、保留空间、索引和采用比例仍存在，实际 kv_bytes_per_token 更高；需要测池容量、峰值并发和有效 token，而非只做位宽除法。

**Q3：FP8 格式和 scale 粒度有什么取舍？静态、动态、校准 scale 各适合什么情况？**
回答要点：E4M3/E5M2 等格式在动态范围、精度和最大值不同，需确认 runtime dtype；scale 可按 per-tensor/per-head/per-channel/block，越细越能贴合局部动态范围但元数据和加载/计算开销更大。静态 scale 由校准/precomputed 固定，开销低但对分布外输入风险大；动态 scale 每请求/批/步统计更适应当前数据但引入同步/归约成本；校准需覆盖任务与长度，scale 变化要与 cache 版本绑定。

**Q4：为什么 K 和 V 不能默认用同一种量化策略？KIVI 说明了什么？**
回答要点：K 的误差改变 attention logits 和 softmax 权重分配，某些通道有固定 outlier，按 channel 量化更合适；V 被 attention 权重加权聚合，按 token 量化可把误差限制在该 token，避免极值影响其他 token 的 scale。二者对层/head 的敏感度也不同，应做 K-only、V-only、KV 联合消融，观察长上下文/检索/高难度任务，而非只看总体困惑度或显存。

**Q5：KV 从写入到回收经历哪些状态？prefix、抢占、swap 和投机解码会带来什么风险？**
回答要点：写入（prefill）、追加 decode、prefix 复用/共享、block 分配、抢占/回收/swap/重算、取消/完成释放、跨实例传输等；prefix cache 绑定模型/模板/位置/scale/权限，跨租户不能直接复用私有历史。抢占需保存或丢弃可恢复状态，swap 有传输与延迟成本；投机解码会临时生成/验证候选 KV，拒绝时需回滚且槽位/最终块边界要正确。状态生命周期与量化版本必须一致。

**Q6：FP8 KV 与分页 allocator 怎样协作？出错时如何从症状定位？**
回答要点：分页管理逻辑连续/物理分散的 token block，量化在 block 内存储 FP8 payload+scale/metadata；allocator 要按量化后页大小分配、预留、回收，page metadata 记录 scale/版本/权限/位置等。症状如质量下降先查 dtype/scale/layout/校准，TTFT/ITL 变差查 kernel/fallback/反量化/带宽，OOM/碎片查 page 大小、水位、预留和并发，错答/引用问题查长上下文评估与 prefix 隔离，不能只改一个参数。

**Q7：FP8 KV 的容量收益怎样变成产品策略和单位成功成本？**
回答要点：容量收益应转化为可容纳活跃请求/上下文长度/并发、减少排队或闲置、降低每成功任务 GPU 成本；但可能引入 prefill/转换开销、质量退化风险、复杂度和回退。可按任务路由：长上下文/低风险高价值或高并发场景试点，高风险/敏感任务保留高精度；灰度中观察容量、TTFT/ITL、质量/安全切片、fallback 和成本，用同基线配对回放判断是否真正优于 BF16/FP8 组合。

**Q8：FP4 KV 前沿证据应怎样解读和验证？上线前需要什么？**
回答要点：当前 FP4 KV 仍多为实验实现/预印本，绑定特定 GPU（如 SM100/103/12x）、模型（GQA/Sparse MLA）、格式/scale、kernel 和配置；二手摘要数字（如存储占比、decode 增益、prefill 无增益、小模型质量下降）只能作候选线索，不能当通用承诺。上线前需目标硬件/模型/页形状/融合 kernel 验证、长短上下文与高难度任务质量、回退与权限、容量/吞吐/P99 和单位成功成本；先在隔离灰度并准备快速回滚。
