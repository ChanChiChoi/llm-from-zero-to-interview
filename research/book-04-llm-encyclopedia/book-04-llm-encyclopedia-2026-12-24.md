# 第四册联网核查与正文复核记录（2026-12-24）

## 范围与方法

本轮按用户要求处理第四册《大模型百科全书》：先联网核对 2025—2026 架构/模型更新，再看书册定位（总纲）、目录、章节中心思想、小章节拆分与正文，补面试题并修正结构/表达问题。第四册是概念索引与跨册导航，正文条目以“定义—公式/形状—LLM 落点—常见误区—深入阅读”为主；本轮新增/修改均保留来源、日期与适用边界，不把发布方信息或二次总结写成独立实验结论。

## 联网发现与正文落点

### 1. 架构机制补充（第 4 章）

- **DeepSeek-V3.2-Exp / DeepSeek Sparse Attention（DSA）**：官方发布页与技术报告说明 DSA 在 V3.1-Terminus 基础上通过继续训练引入，由 lightning indexer 计算 query 对前序 token 的索引分数、选 top-k 候选后再做注意力；发布材料报告长上下文训练/推理效率收益，并将该版本标为实验性。第 4.7 节新增“Learned sparse attention：DSA 一类的动态选择”，区分 DSA 与固定模式稀疏、FlashAttention、线性 attention，并写明 k/索引器/召回/实验版本边界。
  - 来源：https://deepseek.com/news/v3-2-exp ；https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/refs/heads/main/DeepSeek_V3_2.pdf
- **Attention sink**：StreamingLLM 等工作报告保留初始 token 或使用 sink 可缓解长序列/流式注意力分布过度分散；第 4.3 节新增“Attention sink”条目，说明真实 token 与可学习 bias 的区别、非事实信息、不保证长度外推，要求核对 sink 是否训练、位置/mask/KV 生命周期。
  - 来源：https://arxiv.org/abs/2309.17453
- **Qwen3-Next 混合注意力**：官方博客介绍 Gated DeltaNet + Gated Attention 的混合结构，报告约 3:1 层配比、80B-A3B（总参/激活）与训练/长上下文推理对比。第 4.11 节补充该公开设计及“特定模型/训练/厂商报告”的边界，不将比例写成普适最优。
  - 来源：https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd

### 2. 2026 年末模型增量（第 19 章）

第 19 章原有快照截至 2026-10-30。本轮核对到 2026 年 9—12 月的公开资料，在章末新增 19.7 节，仅记录官方可核对声明：

- **DeepSeek-V4.1-Flash（2026-09）**：官方发布页称 552B 参数 MoE、非对称 Causal Encoder–Decoder（input 约 8B active、output 约 16B active）、原生视觉理解；称相比上一代 KV cache HBM 约 1/4、SSD 存储约 1/8；API 使用 deepseek-flash，V4-Flash/V4-Flash-Vision-Exp 临时路由到新模型。参数/架构/KV 数字属发布方声明，未在本地独立复现；发布页未给出完整层结构/训练配方。
  - 来源：https://www.deepseek.com/news/deepseek-v4-1-flash/
- **MiniMax M4 与 MFlashKV（2026-12）**：MiniMax 官方博客称 M4 使用 MSA2（MiniMax Sparse Attention 2）稀疏选择和 KV 块管理；MFlashKV 在 PD 分离架构下让 decode 侧从远端 NVMe SSD 异步读写 KV 块，并利用 MSA2 提前两层选中的 KV 块预取，目标提高并发/降低 HBM 使用。收益依赖其硬件、SSD 池、模型与负载，传输延迟/带宽、选择召回与故障恢复仍需独立验证。
  - 来源：https://www.minimax.io/blog/mflashkv-open
- **Kimi K3（2026）**：Moonshot 平台文档描述其为 2.8 万亿参数模型，基于 KDA（Kimi Delta Attention）与 Attention Residuals，MoE 含 896 专家、每 token 激活约 16 个，原生视觉、100 万 token 上下文，并称完整技术报告后续公布。参数/机制/窗口为文档声明；层结构/训练/评测仍需技术报告与独立复现。
  - 来源：https://platform.moonshot.cn/docs/guide/kimi-k3-quickstart
- **Gemini 4 Argon（2026-10 模型卡）**：Google DeepMind 模型卡将其描述为大规模稀疏 MoE Transformer，支持文本/图像/音频/视频输入与文本输出，输入输出合计窗口最高约 1M；模型卡未披露精确参数/路由/训练配方。该条用于说明“产品模型卡披露”能支持与不能支持的结论。
  - 来源：https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Argon-Model-Card.pdf

### 3. 既有内容核对

- 第 11.11—11.12 节与第 14.46 节已覆盖 MCP（含 2026-07-28 规范）与 A2A；第 15 章已有 43 组高频对比，第 19 章已覆盖 KDA、Gated DeltaNet-2、CSA/HCA、QSA、AttnRes/DCA/mHC/MoVA 等机制轴；本轮未重复添加，重点补 DSA/attention sink/2026 年末增量。
- 第 14 章已覆盖 GRPO、DeepSeek-R1、DAPO、Dr.GRPO、LoRA、QLoRA、RAG、ReAct 等；未把 2026 年末模型宣传数字写成论文/独立结果。

## 本轮结构与正文修改

1. **总纲/设计目录**：原设计目录缺失；新建 总纲.md（书册定位、目标读者、读者结果、19 章内容版图、查阅/条目规范、主线、跨册分工、资料基础）、目录.md 与 19 份章节大纲；在目录/简介补面试题与第 1/19 章结构说明。
2. **H1 与章节编号**：19 个正文 H1 统一为“第 N 章：标题”；第 19 章原无编号的 7 个 H2 整理为 19.1—19.6 + 继续阅读，并新增 19.7；第 15 章 H1 明确为“方法比较与工程取舍（面试高频对比表）”。
3. **第 1 章重构**：原 111 个术语全部平铺为 H2，不符合层级。按章首说明的主题改为 1.1—1.9（线性代数/低秩、概率与语言模型目标、优化与稳定、熵/贝叶斯、泛化与评估、训练配置、强化学习数学、实验统计、公式与证据边界），术语降为 H3；原内容与锚点保留，新增主题导语。第 1 章从“术语堆”变成可按主题查、可沿小节读的结构。
4. **正文补充**：第 4 章新增 DSA、attention sink、Qwen3-Next 段落；第 19 章新增 2026 年末增量快照；正文保留原有教学条目、手算、代码状态与证据边界，没有把百科条目改成项目教程。
5. **面试题**：19 章每章末尾新增“## 本章面试题”8 题，共 **152 题**（含回答要点）；题目覆盖定义辨析、公式/形状、条件与代价、故障与边界，不要求背固定答案。

## 统计与验收

- 正文文件：19 个（第 1—19 章）；正文约 **647,817 字符**；设计目录新增 20 个文件（总纲、目录、19 份大纲）。
- 每章 1 个围栏感知 H1、1 个“## 本章面试题”、8 题/8 答案；合计 152 题/152 回答要点；第 1 章 1.1—1.9，第 2—18 章原小节编号保持，第 19 章 19.1—19.7。
- 书内与设计目录本地链接静态检查 0 失效；git diff --check 通过。
- 未运行正文代码（保留原有代码状态标记）；未重建第四册 PDF；未做公式/表格/Mermaid 渲染验证；未全量在线复核既有外链。

## 未验证与后续

- 第 19 章新增模型声明的数字（DeepSeek-V4.1-Flash KV 比例、MiniMax SSD/HBM 收益、Kimi K3 参数/激活/上下文）均为发布方资料，后续待技术报告/独立复测与实际 serving 负载核对。
- 第 1 章主题重构未改动数学条目内容；若后续需要进一步减少“一句话定义”模板重复，可在不改变术语顺序/锚点的前提下继续优化条目写法，但不删除定义/公式/边界。
- 第四册 PDF 尚未重建；下一轮可检查 PDF 目录中第 1 章 1.1—1.9 与术语 H3 的层级导航。
