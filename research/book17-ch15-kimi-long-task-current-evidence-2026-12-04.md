# 第17册第15章：Kimi 长任务与模型证据（2026-12-04）

## 研究问题与范围

核对 K3 与 K3.1 Pro 的架构/消息格式、当前 API 与 Kimi Code 请求合同、长任务 benchmark 声明，以及 K3.1 Pro 的 serving 状态；同时寻找能帮助初学者区分序列状态与网络深度信息流的机制讲解。此条只记录知识来源、版本和证据边界，不记录章节修改或任务进度。

## 来源与发现

### Kimi K3 技术报告：XTML 消息模板与长任务基础设施

- 来源：[Kimi K3: Open Frontier Intelligence，arXiv:2607.24653v2](https://arxiv.org/html/2607.24653v2)，技术报告 v2。
- 阅读位置：§4.1.1、§5.3、Appendix F（尤其 Appendix F 的 Messages and zones、Channels、Tool calling、Reasoning effort and options）。
- 报告称模板采用 XTML（eXtensible Token Markup Language），用 `[open]`、`[sep]`、`[close]` 和 `[end_of_msg]` 标记消息边界；工具声明和 reasoning-effort 属于全局选项，`tool_choice` 与 `response_format` 可作为单次请求选项，运行中可追加 `tool-declare`。助手正文分为 `think`、`response`、`tools` channel；并行工具调用与结果通过 `tool/index` 对齐。
- §5.3 说明其 1M agentic RL 使用 partial rollouts、外部 KV cache pool、KDA state 与 MLA KV blocks 协同保留，以及运行时信号驱动的 rollout auto-throttling。
- 边界：以上是 K3 技术报告所述模板与训练/rollout 基础设施，不是 MCP/A2A 标准，也不能与 K3.1 Pro 的 API `tool_call_id` 字段互换；报告披露不等于客户能在托管 API 上恢复 GPU cache，也不等于公开完整 RL recipe 或线上成功率。

### Kimi K3.1 Pro API 与 Kimi Code 当前产品文档

- 来源：[Kimi API K3.1 Pro Quickstart](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart)，2026-12-04 访问；阅读 Overview、Basic call、Reasoning effort、Streaming、Structured output、Custom tools and `tool_choice`。
- API 文档列出 `kimi-k3.1-pro` 与 `kimi-k3.1-pro-highspeed`；K3.1 Pro 支持 `reasoning_effort=low/high/max`，API 默认 `max`。多轮对话/工具调用要回传完整 assistant message；每个工具结果以对应 `tool_call_id` 关联后追加。流式响应区分 `reasoning_content` 和 `content`，结构化答案应从 `content` 解析。
- 来源：[Kimi Code Model Configuration](https://www.kimi.com/code/docs/en/kimi-code/models)，2026-12-04 访问；阅读 Model Overview、Usage recommendations、How to Switch Models、Effort mapping and routing rules、FAQ。
- 文档列出六个 Kimi Code model IDs，包括 `k3.1-pro` 和 `k3.1-pro-highspeed`；Code 默认 effort 为 `high`，仅支持 thinking。文档建议更换 model/effort 时开新会话；错误 model ID 可回退到 K2.8 Preview 无 thinking。Highspeed 约 2–3× 模型输出速度、约 2×额度用量是产品声明；文档明确工具和脚本执行速度不因此改变。
- 边界：API 与 Kimi Code 是不同产品入口，ID 和默认值不可合并。Highspeed 速度/额度是厂商当前文档口径，不是独立测量；Kimi API 的字段合同不能推导为所有模型都要暴露或持久化同样的思考字段。

### Kimi K3.1 Pro 固定模型配置

- 来源：[Kimi-K3.1-Pro model card at fixed revision `6d0a0202956796543364d666ab19c6ad1a494ee1`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/6d0a0202956796543364d666ab19c6ad1a494ee1)，2026-12-04 复核；阅读 Model Summary、Architecture、Evaluation Results/footnotes 与配置摘要。章节引用固定 revision，不引用动态 `main` 作为结构快照。
- 固定卡/config 报告总参数 2.8T、激活参数 104B、93 层、69 个 KDA 层、24 个 Gated DSA 层、896 个专家、top-16 路由和最高 1M context；K3.1 Pro 公开配置把 K3 的 24 个 full-attention Gated MLA 层替换为 Gated DSA，index top-k 为 2,048。
- 边界：公开模型卡/config 只支持该 revision 的元数据字段；不能证明本地下载/加载、任意 runtime kernel、cache layout、目标硬件性能或线上请求路径。

### K3.1 Pro 的 vLLM serving 实现说明

- 来源：[vLLM team, “vLLM Delivers Day-0 Support for Kimi K3.1 Pro”](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-11-04-kimi-k31-pro.md)，2026-12-04 访问；该 GitHub `main` 文件为动态分支，文件名/正文日期为 2026-11-04。阅读 TL;DR、KV cache footprint、A KV cache for three kinds of state、Sparse attention DSA 说明。
- 该实现文章称每个 DSA 层同时管理 MLA latent 和 per-token index keys；KDA state 按 request 保存。DSA indexer 为查询给历史 token 打分，选出 top-2,048 后再读取对应 latent。vLLM 使用 packed block cache 组织不同宽度的页面和 KDA state。
- 边界：这是 vLLM 实现说明，缓存布局与性能不能外推为 Kimi API、所有 provider、其他 serving runtime 或所有硬件的通用行为。章节未使用该文中的具体速度数字作为普遍保证。

K3 的旧版部署细节另外按[vLLM 官方 Kimi-K3 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3)复核（文档列出的 recipe 更新日为 2026-11-24，动态页面于 2026-12-04 访问）。其中 MLA 与 KDA 形成两个 cache groups；Blackwell 示例要求打开 prefix caching 才使 `--prefix-match-unit 128` 生效；decode-heavy 场景可选择 DCP。该动态 recipe 仅支持所列 vLLM 配置的实现判断，不应推广成所有硬件/runtime 的固定要求。

### KDA 机制与面向读者的解释

- 一手来源：[Kimi Linear: An Expressive, Efficient Attention Architecture, arXiv:2510.26692v2](https://arxiv.org/html/2510.26692v2)，阅读 §3 KDA、§4 architecture 与 §6 discussion。KDA 是带细粒度 gate 的线性 attention 状态更新；固定状态避免保存随序列增长的完整 token cache，但其有限状态不是原文索引。论文实验与模型配置仅支持作者报告的任务与设置。
- 教学解释来源：[Simon Dong, “Linear Attention, From Scratch to Kimi 3”](https://simondong1.github.io/linear-attention.html)，2026-12-04 访问；阅读固定状态、遗忘/读回/差量写入的逐步示例、KDA token update 及 KDA/MLA 取舍章节。此材料用于找到“状态在每个 token 如何更新”的讲解顺序；它不是独立实测证据，K3 特有 gate 参数须以其论文/固定配置核对。

### Attention Residuals 机制与教学说明

- 一手来源：[Moonshot Team, Attention Residuals, arXiv:2603.15031](https://arxiv.org/abs/2603.15031)，阅读 abstract 与机制章节。AttnRes 以深度方向的 attention 对前序子层表示加权，Block AttnRes 在 block 内保留普通累加、block 间选择表示；论文中机制和成本只支持相应模型及实验设置。
- 教学解释来源：[Sebastian Raschka, “Attention Residuals (AttnRes)”](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/)，2026-12-04 访问；阅读 From a fixed sum to learned weights、Full and Block AttnRes。用于帮助讲解深度轴与序列轴的区别，不作为独立实验验证。
- 边界：AttnRes 不等于会话 memory 或 Agent checkpoint；K3/K3.1 Pro 任务成绩不可单因归因于 AttnRes。

### 长任务 benchmark 声明

- Kimi API Quickstart 报告 Kimi Code Bench 3.0 Long-horizon 中 K3.1 Pro 61.2%、K3 55.95%，以及 Terminal-Bench 4.0 上 65.7%；固定模型卡脚注说明不同评测使用不同 harness/effort，部分专有模型可能 fallback。
- 边界：以上为发布方报告值，不是独立复现、统计显著差异或跨 harness 排名；无逐任务记录和不确定区间时，不应推导生产成功率。K3 首发价格和 Mooncake cache-hit 声明仍是历史发布快照。

## 未验证事项

未调用 Kimi API、运行 Kimi Code、下载或加载权重、运行 vLLM、运行代码演示或 benchmark；没有验证用户目标硬件上的 cache layout、端到端延迟、模型路由或生产 Agent 验收。
