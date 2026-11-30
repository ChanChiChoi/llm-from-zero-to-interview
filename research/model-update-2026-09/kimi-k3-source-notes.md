# Kimi K3 架构来源记录

研究日期：2026-11-26  
用途：为第二十一册第 88 章核对 Kimi K3 的混合注意力、Block AttnRes、Stable LatentMoE、原生视觉入口及公开证据范围。

## 检索范围

检索平台包括 arXiv、Hugging Face、Moonshot AI 官方仓库及研究者/工程师公开技术文章。检索词覆盖 Kimi K3 report v2、KDA bounded decay / delta rule tutorial、Attention Residuals explanation、Stable LatentMoE、Quantile Balancing 和固定 config revision。研究对象限于 Kimi K3 架构；不把 Kimi K3.1 Pro、Kimi Linear、provider/runtime、benchmark 或 Agent harness 当作 K3 架构事实。

## 一手来源

### Kimi K3: Open Frontier Intelligence

- 来源：[arXiv 技术报告 v2](https://arxiv.org/html/2607.24653v2)，Moonshot AI，v2。
- 阅读范围：§2.1 混合注意力及 KDA/Gated MLA，§2.2 Attention Residuals，§2.3 Stable LatentMoE，§2.4 Native Vision，§3.2 scaling law，§3.4 long-context extension。
- 支持：
  - K3 报告架构由序列、深度、通道三个信息混合方向组成：KDA 与 Gated MLA 交替、Block AttnRes、Stable LatentMoE。
  - 每三层 KDA 后接一层 Gated MLA，并在主干末尾增加一层 Gated MLA；模型表报告 93 层、69 个 KDA 层和 24 个 MLA 层。
  - KDA 使用逐 key 通道衰减和 delta 更新；K3 将 Kimi Linear 的负 Softplus log-decay 换成下界为 -5 的 scaled sigmoid，并使用输入相关 full-rank output gate。
  - 报告表 1 给出 2.78T total parameters、104.2B activated parameters、hidden size 7168、96 heads、3,072 expert intermediate width、896 routed experts 与 top-16；摘要将参数量约写为 2.8T/104B。固定配置只能证明字段版本，不等于权重驻留或服务显存。
  - K3 的 log-decay 映射将每通道值限制在 (-5,0)，retention factor 大于 e^-5。报告以 16-token tile 的累计范围说明倒数重缩放低于 e^80、可留在 BF16 动态范围内，使 causal diagonal 与 off-diagonal tiles 都能走 dense Tensor Core 矩阵乘法；这是报告给出的实现理由，不是通用加速保证。
  - Block AttnRes 把层输出按块求和，保留 embedding、完成块和当前块 partial；K3 报告 8 个层块、12-layer size、部分末块及计入 embedding 的 9 个来源。
  - Stable LatentMoE 将 routed experts 放在较窄 latent 空间，shared experts 保持 full-width；K3 报告 896 个 routed experts、每 token 激活 16 个 routed experts 和 2 个 shared experts。Routed 分支聚合后先过 RMSNorm，再投影回 full width；expert 使用 SiTU-GLU；负载均衡采用 Quantile Balancing。
  - K3 的 routed latent width 为 3584，expert intermediate width 为 3072。SiTU-GLU 的 gate/up soft-cap 常数为 4/25，报告给出单个激活乘积绝对值上界 100；该上界不构成整条分支或训练全局稳定保证。
  - Quantile Balancing 对训练批次的 Top-(k+1) 选择取 token cutoff，再以各 expert 的 raw-score/cutoff margins 求目标 quantile bias；bias 只参与 expert 选择，不进入被选 expert 的 mixture weight。更新在下一训练步生效，推理时冻结；大规模计算使用 pooled per-expert histogram 近似 global quantile 并 all-reduce 计数。
  - 原生视觉路径由 MoonViT-V2 编码图像/视频，再经轻量 MLP projector 进入共享 embedding；报告称视觉 encoder 为 27 层、约 0.4B 参数。
  - 作者把约 2.5x scaling efficiency 提升归因于架构、数据和训练改进的组合；不是 KDA、AttnRes 或 LatentMoE 单一组件的因果消融。
  - 报告支持模型训练/配置到 1M-token context 的披露；报告也明确指出长度本身不自动产生长距离能力。
- 不支持：把作者报告的 scaling-law 结果解释成独立复现；把 1M context 字段等同于所有长文任务的准确率保证；把总体能力或速度单独归因于某个架构组件；由模型报告推定未公开的第三方 runtime/kernel 行为。

### Moonshot Kimi-K3 固定配置

- 来源：[Hugging Face config.json 固定 revision f831ab66814297da540d832a5235f8e904f29d06](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)。
- 支持：93 hidden layers、7168 hidden size、96 attention heads、69 KDA 与 24 full-attention layers 的层索引、KDA gate lower bound -5、full-rank gate、NoPE MLA、attn_res_block_size 12、latent MoE width 3584、routed expert intermediate size 3072、896 routed experts、top-16 routing、2 shared experts、max_position_embeddings 1,048,576。模型配置页还标出原生视觉模型类型。
- 不支持：仅凭 config 声称完整权重已下载、模型已在本地加载、目标硬件已验收或服务性能已实测。配置记录的是结构字段，不揭示训练期实际负载分布或独立长上下文质量。

### Kimi Linear 与基础机制来源

- 来源：[Kimi Linear 报告 v2](https://arxiv.org/html/2510.26692v2)。
- 支持：KDA 作为逐 key 通道衰减的 delta-rule 线性注意力；Kimi Linear 的负 Softplus 衰减参数化、KDA/MLA 混合设计和相关实验条件。
- 不支持：将 Kimi Linear 的 3:1 结构、低秩 output gate 或性能数字直接改写为 Kimi K3 配置。K3 的下界衰减和 full-rank output gate 以 K3 v2 为准。

### Attention Residuals 原论文

- 来源：[Attention Residuals，arXiv:2603.15031](https://arxiv.org/abs/2603.15031)，Kimi Team，v1。
- 支持：Full AttnRes 以深度方向 softmax 对此前表示作输入相关加权；Block AttnRes 以完成块表示减少来源存储与通信；论文在 Kimi Linear 48B setting 报告的训练对照。
- 不支持：用 Kimi K3 整体成绩证明 AttnRes 的独立因果收益；把论文的 48B 模型块数、块宽和 K3 的 config 字段混为同一统计口径。

### LatentMoE 原论文

- 来源：[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)，以及 [Kimi K3 技术报告 v2 §2.3](https://arxiv.org/html/2607.24653v2) 对 K3 版本的修改说明。
- 支持：LatentMoE 将 routed expert 的输入/计算维度投影到较窄 latent 空间，再投影回模型 hidden width；原论文的质量/计算观察绑定论文中的模型、训练量与评测设置。
- K3-specific evidence：稳定版本在 routed aggregate 与 up-projection 之间增加 RMSNorm，以 SiTU-GLU 限制两条激活分支，并以 Quantile Balancing 处理大量 routed experts 的负载分配。
- 不支持：把原 LatentMoE 论文的效果数字直接归因到 K3，或据 K3 的 896/top-16 配置断言任意硬件和任务上都更快。

## 教学与解释来源

### KDA

- [Simon Dong, Linear Attention, From Scratch to Kimi 3 (Kimi Delta Attention)](https://simondong1.github.io/linear-attention.html)，2026-08。
- 用途：从二维关联矩阵、outer-product 写入和 query 读取过渡到 delta error correction，再比较 DeltaNet、Gated DeltaNet 与 KDA 的 key-channel decay；适合借鉴“跟踪一个状态对象”的讲法。
- 边界：它是独立教学文章，不替代 Kimi K3 report 与固定 config 对参数和版本的确认；其代码/生产 kernel 说明不作为本章的服务实现依据。

### AttnRes 与 Stable LatentMoE

- [Adrià Flores, Kimi K3 from Scratch: Attention Residuals](https://kimi-k3.adriaflores.com/architecture/attention-residuals/)。
- [Adrià Flores, Kimi K3 from Scratch: Stable LatentMoE & Quantile Balancing](https://kimi-k3.adriaflores.com/architecture/stable-latent-moe/)。
- 用途：将不同深度来源、embedding/块摘要/partial、shared/routed 两条路径、router 选择偏置与混合权重拆开解释，并展示小型实现如何表达这些对象关系。
- 边界：这是独立 from-scratch 教学项目，文章中的缩小配置和实现选择不代表 Kimi 官方实现；事实口径以 Kimi K3 report 和固定 config 为准。

## 适用边界和未决项

- 本来源卡仅支持第二十一册第 88 章的结构内容与证据边界；K3 的训练 recipe、模型权重存储、kernel、serving、工具协议和 Agent 评测应由对应书册独立承接和复核。
- 全模型的 2.5x scaling efficiency 是作者对组合变化的报告，不能隔离单个结构组件。
- attn_res_block_size=12 是配置字段；层块计数解释以 K3 v2 报告为准，避免与 Attention Residuals 原论文/Kimi Linear 的 residual sublayer 数量口径混用。
- Quantile Balancing 的 toy load 例子是报告 Fig. 5 的教学示意，8 tokens、4 routed experts、top-1 的分布不是 K3 实际生产 batch 的负载日志。
- 本轮未下载完整权重，未运行模型、API、runtime、kernel、benchmark 或本地复现实验。
