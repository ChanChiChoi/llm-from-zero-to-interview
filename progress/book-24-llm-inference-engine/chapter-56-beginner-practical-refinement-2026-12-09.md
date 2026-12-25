# 第五十六章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：继续落实从第六册开始向后精修的核心目标：面向小白读者，采用平铺直叙、偏工程实战的讲解，让读者能和资深项目工程师面试官讨论并行 serving 的机制、取舍、故障和验证方法。
- 范围：直接替换第二十四册第五十六章正文，保留已确认的章节锚点；不使用旧 progress 记录决定当前任务范围。

## 诊断与写作决定

旧稿覆盖 replica/TP/PP、collective、KV cache、pipeline bubble、跨 worker prefix 复用和配置选择，但较早进入概念罗列与公式式说明。KV 部分容易把 KV head 分片误写成所有模型都适用的固定行为；block 分配也容易被读者误解成所有 rank 必须持有相同物理 block ID。迁移、配置建议和性能收益缺少适用边界。

新稿以一条 serving 请求路径开篇，将“请求由谁接、模型怎么拆、KV 状态归谁、指标怎么查”作为讲解顺序。通过对照表、请求路径图、状态所有权表、故障情景和 benchmark 决策步骤组合 02 正文锚点的教学形式。明确区分完整副本、TP group、PP stage、rank-local 数据、组内 KV 分布和跨 worker KV 传输；补充 KV 布局随模型与实现变化、缓存目录可能过期、remote reuse 要核对兼容性等约束。

## 研究与证据

- 本轮来源版本、可支持结论和未验证边界：[研究记录](../../research/book-24-llm-inference-engine/book24-tp-pp-distributed-kv-evidence-2026-12-09.md)。
- 复核 vLLM v0.34.0 的 TP/PP 与 Context Parallel 文档、NCCL collective 语义、Sarathi-Serve 论文、vLLM disaggregated prefilling 文档和 NVIDIA Dynamo disaggregated serving 文档。
- 未部署多 GPU/多节点集群；未实测 TP/PP 性能、KV cache 容量、rank 间通信、迁移成本或 cache locality 收益。正文的选择过程是面向目标负载的验证步骤，不是通用参数承诺。

## 修改与校验

- 直接替换 `book-24-llm-inference-engine/chapters/56-tensor-parallel-pipeline-parallel和分布式kv-cache.md`。
- 正文与已确认大纲的 56.0–56.25 及所有子标题锚点精确一致（34/34）；研究记录本地链接存在；代码围栏成对；无行尾空格；`git diff --check` 通过。
- 未运行自动化测试、benchmark 或 PDF 构建。
- 没有改动本册目录、大纲或其他章节。

## 后续

- 按章节顺序继续精修第五十七章及之后章节；不因第五十六章完成而结束整个目标。
