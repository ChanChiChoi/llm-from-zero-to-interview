# 第 21 册第 8 章精修记录

## 本轮范围

- 直接精修 `book-21-transformer-architecture-evolution/chapters/08-causal-mask-prefix-lm-bidirectional-attention与注意力模式.md`。
- 按用户要求没有读取既有 `progress/` 记录，也没有据此跳过章节；依据现有章节主题、书册定位、本轮规范和本轮研究完成。
- 保留 8.1–8.10 的主题范围：可见性、因果、双向、Prefix LM、结构形态、不同 mask 职责、packing、局部窗口和 API 验收。

## 教学改动

- 以“用户问题输入、助手回复生成”的客服对话为锚点，用小型 query-key 矩阵解释允许读取的边，再说明 softmax 遮罩和 next-token label shift。
- 将 visibility、padding、segment boundary、position ID 与 loss mask 分开讲，强调“可见”不等于“计入 loss”。
- Prefix LM 先展示 2+2 token 的可见矩阵，再推广为一般规则；补充单栈 Prefix LM 与 encoder-decoder 的信息流差异。
- 以两条 packed 样本的 block-diagonal causal mask 解释独立样本隔离，并把跨边界 label、position ID 重置与 EOS 分隔拆开核对。
- 对局部窗口保留直接可见范围与跨层传播的区别；对实际调用增加 API 极性、矩形 query/key、全屏蔽行和 KV-cache offset 检查。

## 研究与来源

本轮来源证据和限制写入 `research/book-21-transformer-architecture-evolution/attention-mask-training-patterns-practical-evidence-2026-12-07.md`。在线核对 Transformer causal decoder、BERT 双向 MLM、UniLM 多 mask、UL2 混合目标、NoPE 因果线索、Mistral 7B v1 窗口配置，以及 PyTorch 2.15 Transformer/SDPA 布尔 mask 极性和变长 attention 教程。

## 验收状态

- 保留并检查 8.1–8.10 标题序列。
- 本地链接检查通过：15 个链接目标均存在。
- math 围栏与代码围栏成对；`git diff --check` 通过；研究和进度记录无尾随空白。
- 未新增或运行训练代码。
- 公式实际渲染仍需在目标 GitHub/PDF 平台核验，源码围栏检查不能代替视觉验收。
- 本记录仅覆盖第 8 章，仍继续后续章节。
