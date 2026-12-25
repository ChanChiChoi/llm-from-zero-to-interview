# 第二十四册第二十三章精修记录

- 日期：2026-12-08
- 范围：直接替换 book-24-llm-inference-engine/chapters/23-prefix-caching与prompt-cache.md 正文；未修改 02a 章节契约和标题。
- 核心目标：面向初学者，把机制讲成可追踪的请求过程，并让读者能与资深项目工程师讨论命中条件、调度、资源回收、隔离和效果验证。

## 重写判断

旧稿的知识点覆盖较广，但正文由多个独立示例、伪代码和列表拼接，缓存概念、命中流程、block 生命周期和调度的主线不够连续。部分表述把模型/Tokenizer 版本泛称为 vLLM 的 extra hashes，也容易让人误以为空闲缓存块会额外挤占已分配 KV pool 并直接导致抢占。本轮统一使用一组客服请求作教学锚点，以 token/block 表、请求流程和 block 状态表组合讲解，并把版本实现与部署隔离责任分开。

## 正文处理

- 保留 02a 的 23.0–23.25 全部 26 个锚点，未新增或改动标题层级。
- 用 block size 为 4 的合成 token 序列，贯穿说明两个请求如何共享 8-token 前缀，以及不完整尾块为何不能按 vLLM v0.32.0 full-block 规则命中。
- 结合请求流程和引用计数状态表说明 lookup、touch、free queue、eviction 和 prefill suffix；明确 eviction 与活跃请求抢占的区别。
- 将 Prompt Cache 表述为需按具体产品核实的宽泛名称；区分活跃 KV cache、prefix cache、结果缓存和语义缓存。
- 按 vLLM v0.32.0 官方文档修正 hash extras、cache_salt、hash algorithms、metrics 和 hybrid attention 的版本边界。未宣称本地运行或性能测试。
- 删除不必要的公式和代码片段；本章的机制可由同一场景、流程和状态变化讲清。

## 研究与校验

- 事实证据见 research/book-24-llm-inference-engine/book24-prefix-caching-and-prompt-cache-evidence-2026-12-08.md。
- 正文锚点与 02a 列表逐项比对：26/26 匹配。
- 本地 Markdown 链接均存在；代码围栏、公式定界符和行尾空格检查通过；git diff --check 通过。
- 本章没有公式、代码块或图表，因此未执行公式渲染、代码运行或 PDF 构建。
- 未进行目标读者试读、实际服务压测或源码级版本审计；涉及目标部署收益和模型支持路径时，仍须按目标 release 与 workload 核验。
