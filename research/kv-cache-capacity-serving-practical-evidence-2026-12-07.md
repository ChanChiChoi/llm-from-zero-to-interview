# KV Cache 容量与 serving 管理：实战证据

检索日期：2026-12-07

## 核心证据

| 主题与事实 | 一手来源及证据等级 | 适用边界 |
| --- | --- | --- |
| MQA 在多个 query heads 间共享一组 K/V heads，目标是减少增量 decode 中反复读取的 K/V 状态 | Shazeer, Fast Transformer Decoding: One Write-Head is All You Need（2019），[arXiv](https://arxiv.org/abs/1911.02150)。原始方法论文，证据等级高 | 质量和速度结果属于论文中的模型与实验；少了多少 cache 字节可由结构直接估算，端到端收益仍需测量 |
| GQA 用 query head 分组共享 K/V heads，是 MHA 与 MQA 之间的结构选择 | Ainslie 等，GQA（2023），[arXiv HTML](https://arxiv.org/html/2305.13245)。原始论文，证据等级高 | 论文的 uptraining 与质量/速度结论只适用于其设置；payload 与 K/V head 数的比例关系是假设 head 维度、层数和精度一致时的形状计算 |
| MLA 将 K/V 投影到共同的低秩 latent；DeepSeek-V2 通过解耦 RoPE 路径处理位置敏感 key | DeepSeek-V2 v5 原论文：[第 2.1 节](https://arxiv.org/html/2405.04434v5)。模型技术报告，证据等级高 | 缓存维度、cache 降幅与模型效果是 DeepSeek-V2 特定配置和基线，不可作为任意模型的通用比率 |
| PagedAttention 把逻辑 K/V blocks 映射到物理 blocks，动态分配并可共享前缀 blocks | Kwon 等，SOSP 2023：[论文](https://arxiv.org/html/2309.06180)。系统原始论文，证据等级高 | 论文报告的 end-to-end throughput 和 kernel overhead 是其硬件、基线、版本和 workload 的实测，不代表当前所有引擎；分页不减少同一批逻辑 K/V 元素的 payload |
| 滑动窗口层可限制直接可见历史并使用 rolling cache | Mistral 7B 技术报告：[arXiv](https://arxiv.org/abs/2310.06825)。原始模型报告，证据等级中高 | 窗口大小和行为属于特定模型版本；混合全局/窗口层须逐层计算 |
| KIVI 研究异构 KV 激活分布下的非对称 2-bit 量化 | Liu 等，ICML 2024：[arXiv](https://arxiv.org/abs/2402.02750)。会议论文，证据等级高 | 论文的量化设置、质量与吞吐数据不是通用无损保证；部署须核算 scale/metadata、反量化和任务质量 |
| FlexGen 将权重、激活与 KV 状态纳入 GPU/CPU/磁盘分层调度 | Sheng 等，OSDI 2023：[arXiv](https://arxiv.org/abs/2303.06865)。系统原始论文，证据等级高 | offload 的 latency/throughput 取决于设备、I/O 带宽、batch 和调度；论文数字不推广成通用性能承诺 |
| 长上下文模型的输入长度不直接等价于对任意位置证据的稳定利用 | Liu 等，Lost in the Middle（TACL 2024），[arXiv](https://arxiv.org/abs/2307.03172)。实证研究，证据等级高 | 位置曲线随模型和任务变化；本文只据此要求按位置评测，不把特定曲线推广给所有模型 |

## 容量计算复核

在每层有相同 K/V heads 与 head dimension、K 和 V 使用相同精度的前提下，单请求每 token 的逻辑 payload 为 $2L H_{\\mathrm{kv}}d_hs$ bytes，多请求按各自有效 cache 长度相加。

当 $L=32$、$H_{\\mathrm{kv}}=32$、$d_h=128$、BF16 的 $s=2$ 时，每请求每 token 为 524,288 bytes，即 512 KiB；长度 8192 时为 4 GiB；16 条同长度请求为 64 GiB。将 K/V heads 改为 8 或 1，在其余参数不变时，分别是每 token 128 KiB / 16 KiB，每请求 1 GiB / 128 MiB。按长度 32768 估计，Hkv=32 为 16 GiB，Hkv=8 为 4 GiB。

此公式只计逻辑 K/V payload。层间异构结构、量化辅助数据、分页尾槽、allocator 预留、工作区、权重与设备并行切分须另行处理。

## PagedAttention 论文实测边界

PagedAttention 原论文说明 block table 让逻辑块映射到非连续物理块，按需分配并可共享共同前缀。论文指出每个请求的未填充空间限制在尾部一个 block 内；更大的 block 会增加内部碎片，较小 block 会降低并行读处理效率。原论文还报告，在其 microbenchmark 中，含 block-table 等开销的 attention kernel latency 比高度优化的 FasterTransformer kernel 高 20%–26%；这是特定版本和设置下的 kernel 级结果，应和论文总体 serving workload 的结论分开看。

## 未验证边界

- 本章的容量数字是按模型维度和 dtype 计算的 payload，不是目标 GPU 的实际峰值显存。
- Decode 的 K/V 访问量级不等于每一步测得的 HBM 流量；缓存层级、kernel 和共享方式会改变实际流量。
- Sliding-window、MLA、GQA、量化和 offload 的质量/性能需绑定模型、实现、任务和硬件验证。
- 长上下文验收需分别测配置支持、容量并发和不同位置上的任务效果。
