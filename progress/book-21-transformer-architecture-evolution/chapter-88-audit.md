# 第八十八章精修审计

日期：2026-11-26

## 旧稿诊断与范围决定

旧稿以 Kimi K3 为题，但 27 个 H2 由多轮追加组成，前半介绍 KDA、Stable LatentMoE 和百万 token，后半扩展到训练配方、QAT、Per-Head Muon、MoonEP/sandbox、XTM、Agent harness、benchmark、serving、cache、kernel、vLLM/SGLang、DSpark、ROCm、FlashKDA 和 DFlash。章节主线不断切换，K3 核心架构机制反而缺少连贯解释，架构披露、运行实现和任务结果也容易混为一谈。

本轮采用主题思想不变重写，沿用“Kimi K3 架构案例”的中心主题，按第二十一册的架构职责收束正文。正文现在解释序列、深度和通道三个信息流轴：KDA/Gated MLA 混合注意力、Block AttnRes 和 Stable LatentMoE，并补充 Native Vision 入口与报告证据边界。旧稿中的训练配方、QAT/Per-Head Muon、MoonEP/sandbox、XTM/harness/benchmark、serving/cache/kernel/runtime、vLLM/SGLang/DSpark/ROCm、FlashKDA 和 DFlash 专题没有声称已迁移；后续须在相应书册复核其覆盖位置。

## 研究与关键判断

模型事实以 [Kimi K3 技术报告 v2](https://arxiv.org/html/2607.24653v2) 和 [固定 Hugging Face config revision](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)为准。KDA 版本差异对照 [Kimi Linear v2](https://arxiv.org/html/2510.26692v2)；AttnRes 和 LatentMoE 的基础机制分别回查[原论文](https://arxiv.org/abs/2603.15031)与[原论文](https://arxiv.org/abs/2601.18089)。解释路线参考 Simon Dong 的 [KDA walkthrough](https://simondong1.github.io/linear-attention.html) 与 Adrià Flores 的 [AttnRes](https://kimi-k3.adriaflores.com/architecture/attention-residuals/) 和 [Stable LatentMoE/QB](https://kimi-k3.adriaflores.com/architecture/stable-latent-moe/) 教学材料。来源版本、阅读范围和证据边界见[Kimi K3 架构来源记录](../../research/model-update-2026-09/kimi-k3-source-notes.md)。

正文固定 K3 的 93 层、69/24 KDA/全局注意力分布、3:1 周期后追加 MLA、8 个 12-layer-size AttnRes blocks（末块 9 层）、embedding 加 8 个块级来源，以及 7168/3584/3072 宽度、896/top-16 routed experts 和 2 个 full-width shared experts。机制段落补上 KDA 的预测—误差—定向写入轨迹、下界衰减与 16-token tile 的报告实现理由、深度方向 softmax 读取、LatentMoE 两条计算路径、QB 的选择偏置与 mixture weight 分离、SiTU-GLU 的逐激活幅值界，以及 MoonViT-V2 到共享主干的入口。报告的 1M context 与约 2.5× scaling efficiency 均保留其训练/整体报告条件，不归因到单一架构组件。

## 大纲、正文与配套同步

现行标题为《Kimi K3：混合注意力、Block AttnRes 与 Stable LatentMoE》。正文、[第八十八章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/88-Kimi-K3混合注意力、Block-AttnRes与Stable-LatentMoE.md)、读者目录和设计目录的 6 个 H2、19 个 H3 名称、层级与顺序一致。相关基础章节及 `BOOK_SERIES.md`、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md` 已同步 K3 架构入口与跨册分工。

静态复核还发现 Book24 第 32 章和 `PROJECTS.md` 留有指向不存在的 `kimi_k3_manifest_audit.py` 的引用。Book24 已改为链接固定 revision 的 index，并将索引检查写成验收项；项目目录改为明确该审计器待实现，不再暗示仓库中已有脚本。没有创建空白脚本。该实验属于 serving/artifact 范围，不扩入本章正文。

## 静态验收与遗留项

逐项检查了正文中的 KDA 递推和玩具矩阵更新、bounded decay、AttnRes 权重、LatentMoE 投影与路由、QB 分位数及 SiTU-GLU 公式；玩具值的中间量一致。修正了正文中一处裸露的 `\mathbf{x}`。正文含 13 个 `math` 块围栏，Markdown 围栏和行内美元定界符静态闭合；源码扫描未发现公式区外残留 TeX。正文没有可执行代码。

正文、大纲、两份目录、研究记录和相关进度文件的本地 Markdown 链接已静态解析，目标均存在；`git diff --check` 通过。源码与数学含义静态审阅完成；GitHub MathJax 实际渲染尚未确认，故公式渲染门禁未完成。未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。

遗留项：需跨册复核被移出内容的主讲位置；外链终审、目标读者试读和第二十一册连续复读仍待全册门禁。下一入口为第八十九章《GLM-5：MoE、MLA 与 DSA 的长上下文架构》。
