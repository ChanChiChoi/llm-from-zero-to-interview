# 第二册联网核查记录（2026-12-24）

## 范围与方法

本轮为《第二册：大模型算法进阶与研究判断（124 讲）》做四项复核：书册总纲/定位、目录与章节小节切分、每章中心思想、逐讲正文的读者适配与知识更新。联网检索用于补丁 2025—2026 的架构、对齐、服务和多模态进展，并核对既有正文中的版本/条件；只把可定位来源的事实写入正文，发布方/厂商数字与论文实验均保留其适用边界。

检索日期：2026-12-24。下列链接已通过搜索返回的页面/摘要核对；未做全文逐页精读与独立复现，不能把本记录当作二次评审或性能背书。

## 主要发现与正文落点

### 1. Transformer、稀疏注意力与混合架构

- **DeepSeek-V3.2-Exp / DeepSeek Sparse Attention（DSA）**：官方发布页与 DeepSeek_V3_2 技术报告说明，DSA 在 V3.1-Terminus 上通过继续训练引入，由 lightning indexer 计算 query 与前序 token 的索引分数、再选 top-k 做细粒度 token selection；发布材料报告长上下文训练/推理效率收益，并强调该版本为实验性版本、需要更广泛真实场景测试。正文第 12.10 节据此补充两级计算账本、top-k/索引器召回边界与“发布方评测、特定模型”的限制。
  - 来源：https://deepseek.com/news/v3-2-exp ；https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/refs/heads/main/DeepSeek_V3_2.pdf
- **Qwen3-Next 混合注意力**：官方博客介绍 Gated DeltaNet + Gated Attention 混合结构，报告 3:1 配比（约 75% 层 Gated DeltaNet、25% 标准注意力）、80B-A3B（总/激活参数）及训练成本/长上下文吞吐对比；还提到 512 总专家、10 路由+1 共享专家、MTP 与 Zero-Centered RMSNorm 等。正文第 12.10、23.5 节写入混合比例、状态/kernel 运维与发布方数字边界，不把单一架构的结论外推为通用最优。
  - 来源：https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd
- **gpt-oss 与 attention sinks**：公开拆解材料描述 gpt-oss 使用每头可学习 bias logits 形式的 attention sink、隔层滑动窗口/全注意力、MoE 与 MXFP4 权重；该材料为二手技术分析，正文仅把 attention sink 作为“实现选择/稳定落点”提及，并注明非通用组件/非长度外推保证。StreamingLLM 等早期 attention sink 工作作为学术背景。
  - 来源：https://news.qq.com/rain/a/20250817A02Z5700 （二手拆解）；attention sink 学术背景见 Xiao 等 StreamingLLM（arXiv:2309.17453）。
- 发现的 2026 末国产模型动态（如 CNR 报道的 MiniMax M4、文心 5.5 Flash、混元 Hy4、DeepSeek-V4.1-Flash、Kimi K3 等）属于 2026 年末新闻/发布汇总，未获得正式技术报告逐项核对，不作为第二册核心正文事实；保留为后续跟踪候选。

### 2. 后训练与推理强化学习

- **GRPO、DAPO、Dr. GRPO、GSPO、RLVR**：Qwen GSPO 官方博客给出序列级重要性率与序列级裁剪目标，并报告对 MoE RL 稳定性的改善；清华 AIR/字节 DAPO 发布页给出 DAPO 全称 Decoupled Clip and Dynamic sAmpling Policy Optimization 及四项技术（Clip-Higher、Dynamic Sampling、Token-Level Policy Gradient Loss、Overlong Reward Shaping）。正文第 92.9 节新增专题，区分 GRPO 组内相对优势、DAPO 四项修正、Dr. GRPO 的长度/std 偏差讨论、GSPO 序列级裁剪和 RLVR 验证器风险。
  - 来源：https://qwenlm.github.io/zh/blog/gspo/ ；https://air.tsinghua.edu.cn/info/1007/2401.htm ；https://dapo-sia.github.io/ ；DeepSeek-R1 技术报告 https://arxiv.org/abs/2501.12948
- **长度不变性与无偏性边界**：2026 年预印本 arXiv:2607.23364 在标准结果奖励+GRPO 设定下对“去掉长度归一化即可无偏”的说法提出不可能性定理；正文将其作为预印本边界，提醒 Dr. GRPO 等修正是在偏差间取舍，不是普适解。
  - 来源：https://arxiv.org/pdf/2607.23364
- **Spurious Rewards**：ICML 2026 论文在特定 Qwen2.5-Math-7B 设置报告随机奖励也可提高 MATH-500，正文已在第 57 讲引用，本轮在第 92.9 节再次作为“奖励分数上升需排查能力释放/裁剪偏差/评估污染”的边界。
  - 来源：https://proceedings.mlr.press/v306/shao26d.html

### 3. 推理服务：PD 分离与推测解码

- **Prefill/Decode 分离**：SGLang 官方文档说明 PD 解耦的动机（Prefill 计算密集、Decode 访存密集；统一调度会产生 prefill 中断 decode、DP attention 负载不均），KV 传输后端（Mooncake/NIXL/Mori/Ascend 等）、decode 分配策略（early vs prefill_complete）及并行约束；正文第 69.10 节补充收益、KV 传输瓶颈和非通用吞吐提升的边界。
  - 来源：https://docs.sglang.com.cn/advanced_features/pd_disaggregation.html
- **EAGLE-3 与 Speculators v0.3.0**：vLLM 博客（2025-12-13）介绍 EAGLE-3 草稿模型使用验证模型三层隐藏状态、训练时测试（train-time testing）、离线隐藏状态生成与 vLLM 集成；正文第 70.5 节仅作为工程进展与版本信息，附“加速依赖模型/任务/温度/batch、非线上保证”的边界。
  - 来源：https://vllm.com.cn/blog/2025-12-13-speculators-v030
- **vLLM v1/SGLang 的具体版本与性能数字**未做独立复现，未写入正文作为承诺数字。

### 4. 多模态理解、生成、语音与评估

- **Qwen3-VL**：官方博客报告 Qwen3-VL-235B-A22B Instruct/Thinking、256K 原生上下文（可 Extended 1M）、早期文本/视觉混合预训练、多层 ViT 特征注入、时间戳视频、2D/3D grounding（相对坐标）与 GUI/工具能力；厂商数字限定在其模型/评测。正文第 109.5 节补充其路线要点与边界。
  - 来源：https://qwen.ai/blog?id=qwen3-vl
- **InternVL3**：上海 AI 实验室发布页报告原生多模态预训练、动态分块、V2PE、MPO，1B—78B 版本，MMMU 78B 72.2 分（发布方报告）；正文第 109.5 节据此补充“原生多模态预训练/多任务预训练”的路线差异与不可外推边界。
  - 来源：https://www.shlab.org.cn/news/5444073
- **Qwen3-Omni**：官方博客/技术报告描述 Thinker-Talker MoE、流式语音输出、119 种文本/19 种语音理解/10 种语音生成、长音频与低延迟数字；正文第 12 章已在既有内容中引用 arXiv:2509.17765，并明确“理论/冷启动数字不等于线上 p95”。本轮复核未修改其数字。
  - 来源：https://qwen.ai/blog?id=65f766fc2dcba7905c1cb69cc4cab90e94126bf4 ；https://arxiv.org/abs/2509.17765
- **SigLIP 2 / Qwen3-VL / WBench / LVOmniBench / XModBench / LP-TTS-Bench 等**：第二册第 10—13 章既有内容已引用 2025—2026 的相关论文/预印本/基准；本轮主要复核其版本/日期与“厂商/预印本边界”，没有把搜索摘要中的全部性能数字补入正文。
- **Agentic RAG 综述**（arXiv:2501.09136）与 test-time scaling 综述（testtimescaling.github.io）作为第 7、8 部分的方法背景核对；正文已有自己的机制分析，未把综述分类当作实验结论。
- **RULER**：NVIDIA RULER 仓库给出“声称长度 vs 有效长度”的模型对比与 13 个任务；正文第 77 讲已引用，作为“有效上下文而非接口长度”的依据，不把仓库表格当作本轮实测。
- **VideoVerse 等 2026 视频世界评测**：搜索发现其为 10 维、二元问答+LCS 的 T2V 世界知识评测（媒体/项目介绍），因仅见二手介绍且正文已有 WBench 更直接来源，本轮不写入正文，记录为后续核查候选。

## 本轮正文改动与证据对应

- 新增/改写段落：第 12.10 节（DSA/Qwen3-Next/sinks）、23.5 节（混合比例与运维）、69.10 节（PD 分离）、70.5 节（EAGLE-3/工程版本）、92.9 节（GRPO/DAPO/GSPO/RLVR）、109.5 节（InternVL3/Qwen3-VL）、第 10—13 章若干段（基础 lead-in、117.6/117.7、118.11、119.12 等）与 744 道面试题。每处新事实均附来源或明确为教学示例/框架说明。
- 边界：DeepSeek/Qwen/vLLM/SGLang/InternVL/Qwen3-VL 等性能/价格/延迟/benchmark 多为发布方或项目方报告，未独立复现；DSA 为实验性版本；Qwen3-Next/InternVL3 等结果绑定模型、数据、硬件/评测；2026 预印本（如 arXiv:2607.23364）未经同行评审；注意区分论文结论、官方发布、二次报道和教学构造。

## 未验证与后续

1. 未在 GitHub/目标 PDF 渲染环境运行公式、表格、Mermaid 和代码块；只做静态结构、围栏、链接与题号检查。
2. 未实际运行第 1—13 章任何示例代码；代码状态仍沿用原文标注的“静态审阅，未运行”或教学示例说明。
3. 未全量在线复核书中既有外链；主要核对本轮新增/改写的来源链接与版本。
4. 第 24 讲后出现动态模型（2026 末新闻）未写入正文核心事实，待正式技术报告和独立数据后更新。
5. PDF 未重新构建（当前环境缺 pandoc/xelatex 等），见进度记录。
