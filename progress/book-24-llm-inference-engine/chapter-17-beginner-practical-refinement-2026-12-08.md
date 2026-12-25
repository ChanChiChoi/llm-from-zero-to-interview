# 第十七章面向小白的实战精修

## 目标与范围

- 持续执行用户设定的核心 goal：读者以初学者为主，读完能沿工程执行路径说明机制，并能和企业资深项目工程师讨论适用条件、实现责任、失败边界与成本取舍；不以公式先行或偏学术叙述代替理解。
- 直接替换 `book-24-llm-inference-engine/chapters/17-pagedattention的核心思想.md`，没有新建精修稿目录。
- 完整阅读第十七章 02a 锚点和旧正文，保留 17.0—17.18 及 17.14A 的现行标题与分工；另检查第九章 cache API 承接，以及第十八章 Block Manager 的下一章边界。
- 旧稿在 Block Table 小节连续列出多组地址换算和浪费公式，容易让读者先处理符号；本轮选择“同一组请求的 block 分配轨迹”为主锚点，用映射表、请求状态变化和职责表组合展开，不删除机制必要信息。

## 正文处理

- 从 KV Cache 会随请求增长、而请求结束时间与输出长度不同切入，区分最大长度预留浪费和连续扩容的碎片问题，不把某种历史实现说成所有 serving runtime 的固定做法。
- 用每个教学 block 容纳四个 token 位置的 A/B 请求，追踪逻辑块、非连续物理块、block table、尾块空位、请求增长、物理块回收和等待请求接入条件。
- 将 PagedAttention 解释为分页 KV 的内存映射和 kernel 访问协作；说明逻辑/物理 block、kernel 读取过程，以及 block manager、scheduler、attention kernel 的职责边界。
- 保留块大小取舍、`past_key_values` 与 PagedAttention 的层次差异、continuous batching 关系、prefix sharing、面试类比、误区、练习和 vAttention 对照；把具体共享命中与版本边界写清。
- 收窄 vAttention 主张：只说明 ASPLOS 2025 论文中的连续虚拟地址与 CUDA VMM 按需物理映射设计，以及论文和 CUDA 文档呈现的工程约束；不声称普遍部署或跨 workload 胜出。
- 本轮外部证据、教学来源、检索词及不纳入的性能泛化主张记在 `research/book-24-llm-inference-engine/book24-pagedattention-practical-evidence-2026-12-08.md`。

## 校验与遗留项

- 静态检查：正文 20 个小节标题与当前 02a 一致；代码围栏成对；相对链接可解析；正文没有 TeX 公式；相关文件没有行尾空格；`git diff --check` 通过。
- 未运行测试、代码、模型、CUDA、benchmark 或 PDF 构建；教学 block 轨迹是手工设定，不是本地实现或性能结果。
- `docs.vllm.ai/en/latest` 与 `latest` 文档会变化。`past_key_values` 的物理布局、普通 KV 与 hybrid cache 的前缀命中规则，以及 block manager/kernel 行为仍须按目标 runtime release 核对。
- 本章完成后继续第十八章；整册工作仍在进行。
