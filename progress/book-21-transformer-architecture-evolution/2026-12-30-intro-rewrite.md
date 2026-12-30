# 第二十一册简介重写（2026-12-30）

## 范围与缘由

- 用户消息（本册原话第 1 条，2026-12-30）：按书名定位、不预设其他范围；只要属于 Transformer 架构详解、升级变种与未来架构演进的内容都纳入；按第 25 册/第 23 册简介模式重写第 21 册，并提醒需要联网搜索。
- 本轮只改读者侧 `book-21-transformer-architecture-evolution/简介.md`；总纲、目录、正文及其他册未动。
- 按《Transformer 架构详解、升级变种与未来架构演进》书名完整定位：覆盖 Transformer 基础/信息路由/组件/优势/历史、Self-Attention/QKV/head/子空间/mask/attention pattern、MHA/MQA/GQA/MLA/latent/KV 压缩、FFN/SwiGLU/Gated MLP/MoE/router/shared/fine-grained/latent MoE、Residual/LayerNorm/RMSNorm/PreNorm/PostNorm/mHC/Attention Residual、位置/绝对/相对/RoPE/ALiBi/NoPE/外推/长上下文、Causal/Prefix/Bidirectional/Encoder-Decoder/Decoder-only、并行/表达/scaling/状态/记忆/O(n²)/KV/流式/低延迟、ICL/检索/induction head/lost-in-middle/状态跟踪、Linear Attention/kernel/Performer/DeltaNet/Gated DeltaNet/KDA/state reduction、稀疏/块稀疏/sliding window/global-local/Longformer/BigBird/Reformer/CSA/HCA、SSM/S4/Mamba/Mamba-2/Mamba-3/selective scan/duality/complex state/MIMO、RNN/RetNet/RWKV/Hyena/Mega/H3/卷积/混合、MoE 架构/路由/专家/负载/训练/推理/trade-off、混合架构/Attention+SSM+卷积+MoE+记忆+检索/未来组合、模型家族/配置字段/版本谱系、长上下文/外推/检索/复制/状态/证据、多模态/native/encoder-free/vision/audio/early fusion/connector/omni/any-to-any、训练/推理/系统/硬件/性能/成本、理论/表达力/induction head/算法任务/circuit/identifiability/证据、未来/前沿/争议/模型卡/配置/未知/架构判断，不因现有 95 章或其他册预先缩窄。

## 写法与结构

按第 25 册/第 23 册简介模式重写：

1. 场景开篇：新模型总参数大/激活小/百万上下文/新架构名字/线性注意力/混合 SSM/MoE/MLA/NoPE/CSA/HCA/mHC/attention residual/encoder-free/榜单高分/推理快但说不清改了什么、公式/状态/代价/训练/数据/系统/内核/评测/未知；引出“对象/版本/配置/证据—信息路由/状态/代价—比较/失败—模型谱系/混合/未来”。
2. 10 类角色表：Transformer/架构研究者/算法、模型架构/训练、推理/服务/效率、长上下文/KV/状态系统、MoE/分布式/硬件、多模态/Encoder-Free/Omni、内核/编译器/性能、论文/模型卡/配置/情报/研究、技术负责人/架构/战略/采购、教师/面试官/学生/跨学科；每行写“真正要作出的判断”和“用什么检查与证据”。
3. 六个架构习惯 + 10 个可靠性判断示例：参数大/榜单高、Linear/SSM 替代、MoE 总/激活、MLA/CSA/HCA/NoPE/mHC/Attention Residual/LatentMoE 名称、位置/百万上下文、模型卡/API/配置/内部结构、混合架构、多模态/Encoder-Free/Native、追新模型、Transformer 会不会被替代。
4. “谁适合读，怎样算读完？”：前置、13 条读者结果、完成标准与现有 95 章/950 题关系。
5. 全书任务清单：
   - 统一验收 5 条（对象/版本/配置/证据、机制/公式/状态/代价、比较条件/基线/消融/失败、训练/推理/系统/硬件/成本、未来/替代/混合/多模态/研究条件化）。
   - 第一部分 **A–V 22 组、132 个能力编号**（每组 6 项）：A Transformer 基础/信息路由/组件/优势/历史、B Self-Attention/QKV/head/子空间/mask/attention pattern、C MHA/MQA/GQA/MLA/latent/KV 压缩/缓存、D FFN/SwiGLU/Gated MLP/MoE/Router/Shared/Fine-Grained/Latent MoE、E Residual/LayerNorm/RMSNorm/Pre/PostNorm/mHC/Attention Residual/训练稳定性、F 位置/绝对/相对/RoPE/ALiBi/NoPE/外推/长上下文、G Causal/Prefix/Bidirectional/Encoder-Decoder/Decoder-only/注意力模式、H 并行/表达/Scaling/O(n²)/状态/记忆/ICL/检索/失中间、I KV cache/长上下文/流式/在线/低延迟/压缩/服务/成本、J ICL/显式 token 检索/Induction Head/状态/记忆/Lost-in-the-Middle、K Linear Attention/Kernel/Performer/DeltaNet/Gated DeltaNet/KDA/State Reduction、L 稀疏/块稀疏/局部全局/Sliding Window/Longformer/BigBird/Reformer/CSA/HCA、M SSM/S4/Mamba/Mamba-2/Mamba-3/Selective Scan/Duality/Complex State/MIMO、N RNN/RetNet/RWKV/Hyena/Mega/H3/线性卷积/混合、O MoE 架构/路由/专家/负载/训练/推理/服务/成本、P 混合架构/Attention+SSM+卷积+MoE+记忆+检索/未来组合、Q 模型家族/配置字段/版本谱系 LLaMA/GPT/Mistral/Mixtral/Qwen/DeepSeek/Gemini/Kimi/GLM/MiniMax/Gemma/Nemotron、R 长上下文/外推/检索/复制/状态/多模态/证据、S 多模态/Native/Encoder-Free/Omni/Any-to-Any/视觉/音频/视频/3D/融合、T 训练/推理/系统/硬件/内核/性能/成本/证据、U 理论/表达力/Induction Head/算法任务/状态/记忆/可识别性/证据、V 未来/前沿/研究/争议/模型卡/配置/未知/混合/替代/多模态/长期判断。
   - 第二部分：一个架构分析/新变种项目要留下的 6 类证据表（对象与配置、机制与公式、比较与实验、证据与未知、失败与边界、未来与判断），区分 Transformer/现代改造/替代/混合架构研究与模型/配置/推理/多模态/系统评估项目。
   - 第三部分：12 类常见 Transformer/架构现象与责任边界表（新模型/榜单高贡献不清、线性/SSM 复杂度低但检索/复制/状态弱、MoE 总/激活成本/负载/质量不清、MLA/CSA/HCA/NoPE/mHC/Attention Residual/LatentMoE 被当同类、长上下文接口百万但有效长度/任务差、KV/状态/显存/延迟只按参数/复杂度、模型名/API/反向推内部、混合/多模态/Encoder-Free/Native 宣称通用、训练/后训练/量化/蒸馏/系统收益归架构、单榜/单长度/单模态基准外推、硬件/内核/精度/负载未对齐比较、未来/替代/争议当定论/宣传）。
   - 第四部分：5 组 Transformer 架构术语/指标表（基础/Attention/头/mask/位置/FFN；高效/替代/混合/MoE；模型谱系/配置/长上下文/多模态/系统；训练/推理/系统/硬件/性能/成本；证据/理论/未来/边界）。
6. “没有大 GPU 和 frontier 模型，怎样练习 Transformer 架构分析？”：小配置/手算/改头/MQA/GQA/MLA/窗口/位置/FFN/MoE/状态；公开小模型/配置/论文/模型卡/revision 对照；开源小实现/CPU/小 GPU 测 attention/mask/位置/线性/稀疏/SSM/状态/卷积/MoE/混合/内核；论文/模型卡/第三方/配置证据/未知；短序列/小状态/长上下文/检索/复制/失中间/NoPE/RoPE；玩具 MoE/混合/多模态/Encoder-Free；记录对象/版本/配置/公式/硬件/评测/失败/复现/未知。
7. “怎样阅读本书”：现有 95 章路径（1—23 基础/现代改造、24—50 高效/替代、51—78 谱系/机制专题、79—95 固定版本案例）、岗位路径、A–V 查漏、目录链接；保留 95 章/950 题事实。
8. “与其他书的关系”：与第 1/2/3/4/5/6/7/8/9/10/11/12/13/14/15/16/17/18/19/20/22/23/24 册分工与交叉；本册保留架构与演进完整版图，其他册提供数学/PyTorch/训练/部署/评估/安全/数据/推理/Agent/产品/排障/系统实现与判断。
9. “面试题与使用方式”：保留 95 章、每章 10 题共 950 题事实与自测建议（对象/版本/配置/信息路径/状态/公式/代价/比较/失败/证据/未知）。

## 依据与引用

- 写法依据：第 25 册、第 23 册简介（2026-12-30 版本）。
- 本册旧简介、目录、`写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/总纲.md`、95 章正文与既有 `research/book-21-transformer-architecture-evolution/` 记录（含 2026-12-25 研究复核、线性注意力状态压缩、Mamba-3、KDA/Gated DeltaNet/MLA/NoPE/CSA/HCA/mHC/Attention Residual/LatentMoE、模型卡/配置/版本记录）。
- 2026-12-30 做了 8 组 WebSearch，用于确认 2026 开源模型架构图、Mamba-3、KDA/GDN 状态递推、MLA/KV 压缩、NoPE/Attention Residual/mHC/LatentMoE、MoE 路由、CSA/HCA 稀疏/压缩、Encoder-Free/Native 多模态等版图信号，结果记入 `research/book-21-transformer-architecture-evolution/book-21-intro-2026-12-30.md`；未采用社区/媒体/报告中的参数/层/窗口/压缩率/性能/成本/分数为通用事实。

## 校验

- 简介约 3.39 万字符（33,934）、408 行、1 个 H1；A–V 共 132 个能力编号唯一且每组 6 项；7 张表格列数一致；内部链接 `目录.md` 有效；`git diff --check` 通过。
- 核对正文 95 章文件、每章 10 题共 950 题，与简介一致；未改正文/目录/总纲；未重建 PDF；未运行模型/架构/性能实验。

## 遗留与后续

1. 现有 95 章与总纲已覆盖基础/现代改造/高效/替代/谱系/机制专题/固定版本案例，但新简介按书名扩展为 A–V 132 项完整版图；以下主题在旧稿中较薄弱或仅零散出现，后续需逐项核对并同步总纲/目录/章节：长上下文有效长度/检索/复制/状态、多模态/Native/Encoder-Free/Omni 架构、MoE 训练/服务/通信/成本、混合架构/未来组合、模型配置字段/版本/论文/模型卡/未知/证据、训练/推理/系统/硬件/内核/成本、理论/表达力/Induction Head/算法/可识别性、Transformer 替代/混合/争议/未来判断等。
2. 132 项与现有 95 章的逐项映射尚未建立；若新简介作为核心锚点，应补章节/题组映射和覆盖缺口表。
3. 旧稿中的参数/配置/层/头/专家/窗口/压缩率/性能/延迟/成本/分数/模型/版本事实需按目标日期与条件复核；简介中的分类与术语是覆盖地图，不构成模型能力/性能/兼容/许可/安全保证。
