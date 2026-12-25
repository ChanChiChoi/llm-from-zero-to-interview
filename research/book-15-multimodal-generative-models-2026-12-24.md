# 第十五册多模态与生成模型：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第十五册本轮精修核对 2026 年统一多模态/encoder-free 与视频物理一致性评估资料，并汇总正文已有 2026 来源边界。下列结果绑定论文/摘要/索引的模型、数据、任务和协议；本轮未独立复跑实验，部分资料通过检索摘要/索引阅读。

## 1. Encoder-free 统一多模态：OneCAT（CVPR 2026 论文）

- Li et al., *OneCAT: Decoder-Only Auto-Regressive Model for Unified Understanding and Generation*, CVPR 2026, https://openaccess.thecvf.com/content/CVPR2026/papers/Li_OneCAT_Decoder-Only_Auto-Regressive_Model_for_Unified_Understanding_and_Generation_CVPR_2026_paper.pdf 。
- 检索到的论文摘要/正文报告：OneCAT 用单个 decoder-only 自回归 Transformer 统一理解、生成和编辑；推理时不依赖外部 ViT 或 vision tokenizer，把原始视觉输入直接 token 化/切成 patch embedding 后与文本 token 一起进入主干；用模态专属 Mixture-of-Experts（MoE）把连续视觉 token（理解）、离散视觉 token（生成）和文本 token 路由到不同专家；统一 AR 目标、动态分辨率，以及 multi-scale visual autoregressive 机制与 scale-aware adapter（SAA）降低相对 diffusion 的解码延迟；作者报告跨多模态理解/生成/编辑基准优于部分统一模型。
- 正文写入第 10 章 10.9.3 与第 10.23 资料节、第 13 章 13.11 路线表与 13.18 资料节，明确：这是特定模型/数据/基准与作者报道结果，不等于所有 encoder-free 路线结构相同、不需要 patch/前端/tokenizer，或外部 encoder 在所有任务上无用；高分辨率/动态分辨率/延迟/质量/安全仍受实现/训练/评估条件约束。

## 2. 视频物理一致性：World Models’ Last Exam in Physics（2026 论文/索引）

- 2026 年公开的 *World Models' Last Exam in Physics*（BAAI Hub 论文条目：https://hub.baai.ac.cn/paper/67258dd5-f3a9-47f9-b4ec-995ff74930a5 ）提出一个基于定量物理测量的视频世界模型评估基准。
- 据摘要/页面：包含 40 项受控任务，覆盖力学、光学、流体力学、热学与相变、电磁学、表面张力六个领域；每项由初始图像、生成提示和预定义物理判据组成；评估器结合任务可观测性筛选与任务专属的定量物理测量，可在无需参考视频的情况下检验可观察物理关系。作者在 8 种视频生成模型、1,280 段视频上报告持续物理不一致、任务间差异大，最佳模型总体得分 57.76/100，并在物理关系已知的合成视频上验证测量模块在受控条件下的有效性。
- 正文写入第 8 章 8.16.3 与第 11 章 11.10.3、11.20 资料节，明确其范围/判据/模型绑定；它把部分物理关系变成可验证测量，但不是通用物理理解/机器人控制/自动驾驶安全证明，不能把基准分数外推真实执行能力；未独立复现。
- 检索中还出现“WorldOracle”等 2026 年真机动作驱动世界模型评测平台的中文报道，但本轮未获取其原始论文/官方页面，作为线索未写入正文。

## 3. 正文已有 2026 年多模态来源（保留其边界）

- 第 4/11/13 章引用 OWASP GenAI LLM Top 10 2026 / LLM01:2026（图片、音频、视频、文档、工具输出/持久记忆都可能成为 prompt injection 入口；风险分类与缓解指导不等于实测发生率/认证）。
- 第 9 章引用 mu-bench v1（电话关键字段/数字/实体与规范化器改写的 2026 预印本）；第 10 章引用 MME-Unify/XModBench ICLR 2026、Unison、Dynin-Omni 2026 预印本及 Qwen3.5-Omni 技术报告；第 14 章引用 Qwen3.7 Plus 官方托管文档（2026-05-26 snapshot/上下文/输入输出限制）。它们均按模型/数据/协议/日期限定，不互相替代。
- 检索返回的实时语音产品横评/SEO 营销页包含未核实的延迟、成本、通过率与“全 AI 面试官/统一模型”等宣传，未写入正文；本册只保留官方/论文/标准与已记录条件。

## 4. 使用边界

- 多模态模型/API/视频/音频/图像生成/评测基准/模型卡与安全政策更新快；版本、模型 ID、分辨率、帧率、采样器、数据、硬件与时间都会改变结果。论文/官方页面/厂商材料只支持各自公开条件，不构成目标系统质量/延迟/安全/合规保证。
- 正文教学例子、token/预算/成本/形状/生成参数为工程假设；代码状态按静态审阅/已验证环境保留；本轮未运行新模型/未独立复现 OneCAT 或物理基准；引用 OneCAT/物理基准/已有 2026 资料均注明来源、版本/日期与未验证范围。
