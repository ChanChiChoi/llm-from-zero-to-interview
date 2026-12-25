# 第 38 章《KV Cache 迁移、共享和路由》精修记录

- 日期：2026-12-09
- 正文文件：book-24-llm-inference-engine/chapters/38-kv-cache迁移共享和路由.md
- 方向：面向初学者，先从 KV 是什么和一次 P→D 交接讲起，再进入数据量、布局、路由、故障和多租户；用可追踪流程、比较表和练习支持资深工程师面试讨论。
- 范围：按中心思想不变重写，保留原 H1、40 个章节锚点与顺序，直接替换原正文。

## 旧稿问题与修订决策

- 旧稿覆盖面充分，但“Decode 通常必须先预留 KV blocks”、Push/Pull 与底层 DMA 方向的关系、block IDs 可直接作为跨 worker address 等说法过于确定，需按通用抽象与具体版本区分。
- KV 大小算例改为标准全注意力 Transformer 的早期估算，并补充 GQA/MQA、TP、KV 量化、滑动窗口、MLA/混合架构和实际 allocator 布局等限制。
- 将 copy/migrate、pull/push 控制语义、共享访问与多级 KV service 分成不同轴，避免把共享直接等同于零拷贝或远端每 token 读取。
- 以交接状态和逻辑 block 映射解释 paged KV；强调 worker-local block ID 不等于可跨 worker 使用的全局地址。
- 补充目标 reservation 的时机权衡、session/迟到通知、源与目标生命周期、layout/rank 映射、cache locality 与 admission、租户缓存隔离。
- 以官方文档和论文的版本边界给出当前实现例子；研究资料及未验证边界记录于 research/book-24-llm-inference-engine/book24-kv-cache-migration-sharing-routing-evidence-2026-12-09.md。

## 校验

- 检查正文 H1/H2 与大纲 H1/章节 H3 锚点一致。
- 检查 Markdown 围栏、公式源码、外链/本地链接及空白。
- 运行 git diff --check 检查本章与记录文件。
- 未运行服务、测试、基准或硬件传输实验；公式目标平台渲染验收待完成。
