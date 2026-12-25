# Book 12 第七章精修记录

## 目标与范围

- 直接修订 `book-12-career-interview-playbook/chapters/07-deployment面试.md`。
- 依据目录交付目标“资源估算和权衡说明”，保留章节标题结构，强化面向新手的请求走查、状态追踪、手算、工程取舍与面试表达。
- 公式前先交代它要回答的实际问题，并在可复算处先给具体请求、配置或容量账本；复杂推测解码增加完整阶段骨架和拒绝分支执行轨迹。
- 未使用既有 progress 记录判断章节是否“无需修改”。

## 本轮修改

- 为 TTFT、TPOT、KV 占用、请求 token budget、KV 接纳、权重显存、量化误差、RAG 指标、工具成功率、请求时延、单位成功成本、改动差值和 Little 定律补充或前移具体算例。
- 为 paged KV 加入跨请求引用计数和取消回收轨迹；为 continuous batching 加入请求加入/退出的执行例子。
- 将资源公平从抽象调度分数改成带权 token 进度和等待老化的数值说明，并给 chunked prefill 添加交错调度轨迹；补明 KV 估算式只适用于标准 K/V layout。
- 用代码式伪代码呈现 speculative decoding 的提案、并行验证、接受、残差修正、候选丢弃、KV 对齐和全接受后的 bonus token；用两 token 分布演算说明拒绝采样如何保持 target 分布。
- 在部署评估矩阵后增加基于本章合成故障案例的口头面试回答，将 TTFT、TPOT、OOM、缓存权限、临时止损和回归证据串联起来。
- 用本轮联网核验了 PagedAttention、DistServe、vLLM v0.33.0 KV cache / disaggregated prefilling 文档及原始 speculative decoding 算法。新增外部证据见 `research/book-12-career-interview-playbook/book12-chapter07-deployment-interview-evidence-2026-12-01.md`。

## 验收状态

- 第四至第七章本地 Markdown 目标、代码/公式围栏闭合和结尾换行静态检查：通过；第七章有 24 个 math 环境。
- `git diff --check`：通过。
- 本轮没有执行正文中的代码片段。
- PDF / GitHub 公式可视渲染：未验收，不能声称公式已视觉通过。
- 后续继续精修第八章及之后内容；当前书系目标仍在进行中。
