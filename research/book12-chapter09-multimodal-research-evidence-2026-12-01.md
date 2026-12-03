# Book 12 第九章：多模态与研究判断证据核验

日期：2026-12-01

## 本轮用途

本轮按“面向小白、以实战为主、能与资深项目工程师讨论机制和取舍”的目标精修第九章。重点核对图像 patch 表示、CLIP 对比目标、扩散与 latent diffusion、视频/语音评测、benchmark 评分协议和数据切分。公开论文的分数只按论文自身模型、样本、版本和评估流程解释。

## 一手方法来源

- CLIP：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, arXiv:2103.00020，https://arxiv.org/abs/2103.00020。用于核对图文对比目标和 zero-shot 分类的机制；不将共享相似度空间外推为细粒度视觉推理能力。
- ViT：Dosovitskiy et al., *An Image is Worth 16x16 Words*, arXiv:2010.11929，https://arxiv.org/abs/2010.11929。用于 patch 序列与视觉 token 的解释；章节中的 224/448 计算是按 patch=16 的教学算例。
- DDPM：Ho et al., *Denoising Diffusion Probabilistic Models*, arXiv:2006.11239，https://arxiv.org/abs/2006.11239。核对前向加噪、噪声预测和逐步采样的基本描述。
- Latent Diffusion：Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, arXiv:2112.10752，https://arxiv.org/abs/2112.10752。用于 latent 空间降维和解码器信息损失的说明。
- DiT：Peebles and Xie, *Scalable Diffusion Models with Transformers*, arXiv:2212.09748，https://arxiv.org/abs/2212.09748。用于 latent patch Transformer 和成本/规模取舍。
- Whisper：Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, arXiv:2212.04356，https://arxiv.org/abs/2212.04356。用于弱监督语音识别路线；章节避免将特定版本的质量和延迟泛化为所有部署。

## 本轮重点评测证据

- VBench-2.0：*VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness*, arXiv:2503.21755，https://arxiv.org/abs/2503.21755。论文定义 Human Fidelity、Controllability、Creativity、Physics、Commonsense 五类及 18 个子能力，并组合通用 VLM/LLM 与专用检测器。章节用它说明分维度评估，不把模型级人评相关性说成逐样本 judge 已可靠，也不把视频逼真等同于世界模型。
- LongShOTBench：Kurpath et al., *A Benchmark for Omni-Modal Reasoning in Long Videos*, arXiv:2512.16978v2，https://arxiv.org/abs/2512.16978v2。v2 页面记载 274 段视频、3,401 个样本、4,893 轮问答；4 位专家对分层抽取的 400 条 rubric 判据复评，三评审器集成 Cohen's κ 为 0.753，人类 leave-one-out 参考均值为 0.672、范围 0.61–0.76。该结果仅支持该 benchmark、抽样和评分协议。本轮已将正文来源标题修正为论文正式标题，避免误将 benchmark 名称当作论文标题。
- DocInsights：Harish, *Most of a Document-VQA Score Is Answer Formatting*, ACL Anthology 2026.docinsights-1.6，https://aclanthology.org/2026.docinsights-1.6/。论文摘要报告，在其 Qwen2.5-VL-3B DocVQA 协议中，移除 harness 追加的简短回答后缀后 ANLS 从 94.2 降至 7.5，并指出输出长度和评分器可显著改变分数。章节明确将其限定于论文设置，未沿用未能由当前可见 ACL 摘要核实的样本数。
- WSI 数据泄漏审计：Zhang et al., *Auditing Data Leakage in Whole-Slide Image Multimodal Benchmarks*, arXiv:2607.12278v1，https://arxiv.org/abs/2607.12278。论文报告 TCGA 衍生病理 benchmark 的病例级 train/test 重叠为 92.3%–100%，机构来源也高度重叠。该结果限于全切片病理生态；章节只将其用作“按实际部署边界分组留出并审计来源”的案例，没有推成其他视觉任务的一般泄漏率。
- 提示注入：OWASP LLM01:2025，https://genai.owasp.org/llmrisk/llm01-prompt-injection/。核验图片/外部文件可承载间接提示注入，以及 RAG、微调等不能单独消除该风险。正文继续强调服务端权限、最小能力和高影响动作的独立审批。

## 对正文的影响

- 用一张企业发票与合同核对任务贯穿解释：从图像尺寸、视觉 token、字段读取、证据区域、计算、检索到发布评估。
- 对 CLIP、WER、扩散、视频 token、综合评分、证据支持率、配对实验和研究优先级等部分先给任务或算例，再给公式和指标。
- 保留错误边界和适用条件：token 数不等于端到端 FLOPs；WER 不代表语义错误率；judge 校准只对本任务与协议有效；答案正确不等于证据充分；汇总分不能抵消独立高风险门槛。
- 加入按患者/客户/文档族/时间分组留出的工程检查建议，并注明 WSI 研究的领域范围。

## 尚未验证的边界

- 未执行章节 Python 代码；代码块未改动。
- 已做 Markdown 源码与链接目标静态检查，但未在 Pandoc/PDF 或目标渲染平台检查公式视觉效果。
