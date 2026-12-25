# 第五十一章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：继续落实用户明确的书系精修目标，从第六册开始向后持续处理；以小白能看懂为底线，训练读者说明执行机制、设计理由、工程取舍、失败处理和成本收益，能与资深项目工程师面试官讨论。采用平铺直叙、具体请求状态和实践视角，避免以抽象公式开场。
- 范围：仅实施第二十四册第五十一章正文，直接替换原章节文件。没有用旧 progress 状态来决定本轮范围。

## 诊断与写作决定

本章中心思想仍然有效，采用“主题思想不变重写”。旧稿覆盖 preemption、recompute、swap、scheduler、metrics 和测试，但多处从状态类、Python 代码及伪代码直接开始，缺少先看清资源为什么不足、暂停某个请求究竟能释放哪些 blocks 的贯穿过程。

重写保留 51.0–51.31 全部大纲锚点，新增内容留在既定结构内。先用 8-block pool 和三个请求说明一次分配失败，再用资源表解释 shared block 为什么不能按 request table 数量直接释放。随后组合状态转换表、一个短 recompute 状态更新代码段、swap 双侧 block table 和失败路径，串起暂停、恢复及可观测结果。

正文明确将当前 vLLM V1 的 RECOMPUTE 事实限定到当前公开文档；区分旧式 swap-space preemption 与 KV cache offloading；说明 recompute 要保留 prompt 和已生成 output token；强调 prefix-cache 命中和实际释放量都不能预先保证。未将任何硬件成本模型或性能数字写成普遍结论。

## 研究与证据

- 本轮资料、版本边界、支持范围及未验证事项：[研究记录](../../research/book-24-llm-inference-engine/book24-preemption-recompute-swap-evidence-2026-12-09.md)。
- 复核了 vLLM 当前 Optimization and Tuning 与 V1 metrics 设计说明；参考以 vLLM v0.32.0 为路线的 LLM and VLM course 状态轨迹；结合既有 PagedAttention 与 KV block manager 研究资料。
- 没有运行引擎、迁移 KV、做 CPU/GPU copy 或压测；延迟、吞吐和 recompute/swap 的现场成本均未在本地验证。

## 修改与校验

- 直接替换 book-24-llm-inference-engine/chapters/51-实现preemption-recompute和swap.md。
- 静态检查：正文锚点与对应大纲逐项一致（32/32）；本地研究记录链接存在；tilde 代码围栏闭合；无行尾空格；git diff --check 通过。
- 未运行自动化测试或 PDF 构建。代码仅为章节内教学状态更新示例，没有声称其在项目环境运行通过。
- 没有改动第二十四册的目录、章节大纲或其它配套资料。

## 后续

继续按章节顺序进入第五十二章；此记录只确认第五十一章的正文修改，不代表第二十四册或后续书册完成。
