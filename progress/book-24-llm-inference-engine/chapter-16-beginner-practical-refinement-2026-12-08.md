# 第十六章面向小白的实战精修

## 目标与范围

- 依据本轮核心 goal：从第六册起继续检查和精修后续正文；让初学者能沿真实请求路径理解系统，并能向企业资深项目工程师解释实现责任、指标取舍和失效边界；讲解平铺直叙、偏工程实践，避免公式先行。
- 直接替换 `book-24-llm-inference-engine/chapters/16-vllm解决什么问题.md`，没有新建精修稿目录。
- 完整阅读第十六章 02a 锚点和旧正文，保留 16.0—16.17 的章节契约；未根据旧 progress 决定章节处理范围。
- 使用 A/B/C 请求流、block table 和请求生命周期解释 vLLM 的系统问题；将 PagedAttention 论文、Orca 调度思想与检索时 vLLM V1 文档的实现描述分层。

## 正文处理

- 从 MiniEngine 的固定 DecodeGroup 与简化 cache 边界切入，说明请求完成、等待请求加入、KV 空间增长和运行集合变化带来的工程问题。
- 以逻辑 KV block 到非连续物理 block 的映射解释 PagedAttention；补上按需分配、部分尾 block、block table、引用关系与回收成本，并说明操作系统分页仅是类比。
- 用 A/B/C 的两段时间线比较静态 batch 和迭代边界重新调度；明确 Orca 是提出相关 scheduling 思想的另一套系统，不把它与 vLLM 当前实现画等号。
- 说明 vLLM V1 文档中的 API Server、Engine Core、scheduler、KV manager 和 GPU Worker 职责；对 token-budget loop、chunked prefill、抢占和重算行为明确标注版本边界。
- 串起请求接入、prefix cache 检查、block 分配、模型执行、输出、完成清理的路径；提醒缓存命中取决于 token/block 前缀与驻留状态，不由文本语义相似保证。
- 增加面向面试和选型的讨论路径：engine 与企业平台边界、runtime 对比条件、源码阅读顺序、常见误区与追问。
- 来源、检索时间和不可外推边界记在 `research/book-24-llm-inference-engine/book24-vllm-scheduler-kv-evidence-2026-12-02.md` 的“2026-12-08 补充”节。

## 校验与遗留项

- 静态检查：正文 18 个小节标题与当前 02a 的 16.0—16.17 锚点一致；代码围栏成对；无 TeX 公式块；引用的相对研究记录路径存在；执行 `git diff --check`。
- 没有运行代码、测试、benchmark、模型推理、vLLM 服务或 PDF 构建；章节没有本地性能结果。
- vLLM 内部架构和默认行为仍须对照目标部署 release 核实；本轮依据 `latest`/`stable` 文档和论文，没有 checkout 某个 tag 审阅源码。
- block 大小、硬件、模型架构、cache dtype、前缀命中和 workload 均会影响实际收益；不能从论文结果推断固定性能提升。
- 本章完成后继续第十七章，整册精修仍在进行。
