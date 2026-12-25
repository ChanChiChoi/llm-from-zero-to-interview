# Kimi K2.6 架构与推理证据（2026-11-26）

## 研究范围

- **问题：** K2.6 公开资料支持哪些模型结构事实；其图像/视频架构能否从 K2.5 资料重建；Agent Swarm 与 KVV 分别属于模型内部还是外部运行系统？
- **读者与落点：** 第二十一册第 90 章，目标是让读者沿模型信息路径解释架构，并区分模型、harness、推理实现和验收证据。多模态通用结构回链第十五册；Agent 协作回链第十七册；serving 与完整验收回链第二十四册。
- **检索日期与方法：** 2026-11-26；使用 Web Search/Open 官方网站和 arXiv 页面。检索词包括 Kimi K2.6 model card architecture MoonViT MLA config、Kimi K2.5 technical report visual architecture MoonViT-3D、Kimi K2 technical report MoE MLA、Kimi K2.6 Agent Swarm current model、Kimi Vendor Verifier tests、MLA lecture notes/tutorial。研究事实以论文或官方发布为准；课程 notes 与作者博客仅用于理解和讲法。
- **证据标签：** 本记录中的固定模型卡字段为 source-backed；发布方描述的 Agent Swarm/KVV 为发布方材料，不是独立复现；视觉结构迁移到 K2.6 的部分为基于官方架构继承声明的推论。

## 来源与阅读范围

| 来源 | 类型、版本与阅读位置 | 支持什么 | 不支持什么 |
| --- | --- | --- | --- |
| [Kimi K2.6 Hugging Face 模型卡固定 revision](https://huggingface.co/moonshotai/Kimi-K2.6/blob/81bcaaa7947338ce2641983d98947bca0cc1a4d4/README.md) | Moonshot 发布方模型卡；revision 81bcaaa7947338ce2641983d98947bca0cc1a4d4；2026-11-26 阅读 Model Introduction、Model Summary、Deployment 段 | 模型卡公开的约 1T total/32B active、61 层、384 experts/top-8、一个 shared expert、MLA、256K、MoonViT/400M 等字段；K2.6 与 K2.5 架构相同的发布方声明 | 完整权重布局、每个字段的实现定义、训练配方、K2.6 独立技术报告、目标后端真实运行、生产显存和 SLO |
| [Kimi K2.5: Visual Agentic Intelligence v2](https://arxiv.org/abs/2602.02276v2) | Moonshot 技术报告，arXiv 2602.02276 v2；2026-11-26 阅读 §4.1–4.3，重点为 Foundation、Model Architecture、MoonViT-3D、Pre-training Pipeline | K2.5 以 K2 为基础；三段视觉架构为 MoonViT-3D、MLP projector、Kimi K2 MoE；原生分辨率 patch packing、最多四帧组成时空体、空间/时间共享视觉注意力、projector 前四倍时间池化 | 这些训练阶段、数据量和实验结果是 K2.6 独有披露；模型卡未说明的 API 预处理或每个请求的真实 token 数 |
| [Kimi K2: Open Agentic Intelligence v2](https://arxiv.org/abs/2507.20534v2) | Moonshot 技术报告，arXiv 2507.20534 v2；2026-11-26 阅读摘要与 §2 Pre-training、§2.3 Model Architecture | K2 的 trillion-parameter MoE 与 MLA 主干背景、384 experts/top-8/1 shared 等报告字段，以及报告说明的训练事实 | 不证明 K2.6 单独训练细节、K2.6 的 shared expert 激活/组合规则，也不提供当前推理后端性能 |
| [Kimi-VL Technical Report](https://arxiv.org/abs/2504.07491) | Moonshot 技术报告，arXiv 2504.07491；2026-11-26 阅读摘要及 MoonViT 相关线索 | MoonViT 的原生分辨率视觉编码器研究前史和后续追踪入口 | 不把 Kimi-VL 的权重、尺寸、效果或模型组件直接迁移给 K2.6 |
| [Kimi Agent Swarm 帮助页](https://www.kimi.com/en/help/agent/agent-swarm) | Moonshot 动态产品帮助页；2026-11-26 阅读 Agent Swarm Capabilities | 页面称 Agent Swarm 随 K2.5 首发、K2.6 时升级；发布回顾用 300 sub-agent instances、超过 4,000 tool calls，后文又写最多 4,000 steps；另称大规模搜索 critical steps 减少 3–4.5 倍、执行时间最高缩短 4.5 倍；当前页称 Swarm 由 K3 驱动 | 页面未定义 tool calls 与 steps 是否严格等价，也未提供足以独立复核的并行基线协议；速度与步骤收益属于发布方主张，不能据此推断 K2.6 checkpoint 内含 Agent 子模型结构或确认通用速度提升 |
| [Kimi Vendor Verifier](https://www.kimi.com/en/blog/kimi-vendor-verifier) | Moonshot 官方项目说明；2026-11-26 阅读测试类别、K2VV 与测试环境段 | KVV 面向不同推理实现的参数、视觉、长输出、tool-call 与完整 Agent 流程检查；发布方说明其测试范围 | 通用模型能力排名、所有环境中的实现正确性、对任何部署都有效的性能保证 |
| [Harvard CS2680 LLM Serving Basics 课程 slides](https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf) | 课程讲义；2026-11-26 阅读 MLA compression/reconstruction flow，标注为 advanced | 用“压缩并缓存 latent，按需恢复 K/V”的步骤解释 MLA 的缓存直觉 | K2.6 专属 MLA 维度、实际缓存字节数或后端布局 |
| [Sebastian Raschka: Multi-Head Latent Attention](https://sebastianraschka.com/llm-architecture-gallery/mla/) | 作者教学材料；2026-11-26 阅读摘要和图示 | 直观对比完整 K/V 与低秩 latent cache，辅助讲解结构与缓存对象 | K2.6 专属配置及普遍节省比例 |
| [Kimi K2.5 与 Kimi K2.6 Agent Swarm 来源记录](../跨册专题/智能体与工具/agent-swarm-runtime-evidence-2026-11.md) | 本仓库 2026-11-16 的公开来源卡；复核其中官方博客/模型卡/config 的证据边界 | Agent 规模与 K2.6 MoE 配置属于不同层次，旧研究访问日期与来源链 | 替代本轮对当前动态帮助页的复核 |

## 核心发现和边界

1. K2.6 固定模型卡直接列出模型级字段：约 1T 总参数、32B 激活参数、61 层（含一个 dense layer）、384 个专家、top-8、一个 shared expert、7168 attention hidden dimension、MLA、256K context、MoonViT 和约 400M vision encoder。使用“约 1T”遵循该模型卡显示精度；其他报告版本中的更精确计数不混进这个字段表。
2. K2.6 模型卡明确声明它与 K2.5 使用相同架构，并称部署方式可复用；K2.5 报告明确给出三组件视觉路径。将 MoonViT-3D、四帧时空体、时间池化和 MLP projector 用来解释 K2.6，是沿发布方版本关系做的重建，不等同于 K2.6 独立报告重新披露。
3. K2.5 报告说 MoonViT-3D 面向原生分辨率，按 patch packing 处理图像，并将最多四帧作为时空块；同一视觉注意力沿空间和时间运作，projector 前 temporal pooling 对时间维做四倍压缩。该比例是特定模型架构描述，不是所有视频输入、token 数或服务预处理的统一压缩率。
4. 模型卡中的 total、active、layer、expert、context 和 vision 参数各自描述不同对象。它们不直接给出驻留权重、每请求 cache bytes、通信、workspace、吞吐、延迟或有效检索质量；本轮不把部署命令和发布方模型卡字段当作运行测量。
5. 固定 K2.6 模型卡写 300 个 sub-agent 和 4,000 个 coordinated steps；官方帮助页称 Agent Swarm 随 K2.5 首发、K2.6 时升级，在发布回顾中写 300 个 sub-agent instances 和超过 4,000 次 tool calls，后文又写 up to 4,000 steps，并注明现行 Swarm 由 K3 驱动。页面没有定义 steps 与 tool calls 是否严格对应，因此正文保留来源原词，不认定二者完全等价，也不把它们作为两项独立指标。页面的并行收益描述属于发布方主张，不是本章独立复现。多 Agent 的通用任务图、权限、artifact、恢复与预算由第十七册负责。
6. KVV 官方说明将 pre-flight、OCRBench、MMMU-Pro、AIME2025、K2VV ToolCall 和 SWE-Bench 用于排查参数、视觉、长输出、tool-call 与完整 Agent 流程问题。它是推理实现验收项目；官方示例和测试成本不是独立模型 benchmark，也不能证明模型架构在所有实现中等价。
7. 本章不复述完整 native INT4、API thinking/reasoning_content 协议、服务调度、cache 实现和 Agent 状态恢复。这些内容分别归第九十四章、第二十四册和第十七册；K2.6 的质量/效率结论仍须固定任务、revision、工具、harness 和 verifier。

## 检索词与停止判断

本轮组合检索了 Kimi K2.6/K2.5/MoonViT/MoE/MLA 的论文与官方模型资料，以及 MLA tutorial、lecture notes、Agent Swarm product page 和 Vendor Verifier。关键结构事实有能直接支持的官方模型卡或作者报告；K2.6 单独训练与生产实现中未公开的部分保留 unknown。对章内范围而言，现有资料已能区分模型架构主线和系统验收边界，继续查找排行榜或产品套餐不会改变结构决策。
