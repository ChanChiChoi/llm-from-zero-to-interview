# 第四章《设计推理平台》实战化精修记录

- 日期：2026-12-01
- 修改文件：`book-11-system-design-interview/chapters/04-设计推理平台.md`
- 修改方式：中心不变的正文重写，直接替换原章节。

## 章节中心与交付物

保留目录中的中心问题“怎样调度模型与请求以满足容量和延迟目标”，保留请求调度图和资源瓶颈分析这一交付物。没有改变章节从模型注册与发布、请求接入、资源预算、调度与执行、响应和释放状态的系统边界，保留原章节 4.0–4.25 编号。

## 讲解重组

- 用一条 12,000-token 长上下文请求作为读者锚点，从网关、Admission、路由、队列、Prefill、Decode、流式传输一直走到用量记录。
- 以请求阶段表、状态表、batch 轮次表、服务池表、KV 预算算例和混合流量容量案例呈现机制；不以符号推导开篇。
- 将关键算术放在读者已经看到工作量或状态以后，并明确所有流量、SLO、GPU 吞吐、质量结果和故障场景都是教学假设。
- 解释整组调度、chunked prefill、KV 管理、量化、投机解码、阶段解耦、扩缩容、缓存、流式取消和故障恢复各自解决的问题与成本，避免把技术名词写成默认优化。
- 保留 Embedding、Reranker、多模态、模型发布与转换、队列公平性、流式审核、多租户隔离和供应链内容。
- 对论文结果、当前 stable 文档、Kubernetes 基础设施能力、协议标准和示例假设分别注明证据边界。

## 研究记录

本轮核对补充写入 `research/book-11-system-design-interview/book11-chapter04-inference-platform-structure-evidence-2026-12-01.md`。检索了当前 vLLM APC、调度和量化文档，Kubernetes Device Plugin/HPA 文档，WHATWG SSE 标准，以及 Red Hat 工程文章和 Orca、PagedAttention、FlashAttention、Sarathi-Serve、DistServe、Mooncake、Speculative Decoding、SLOWeave、Kairos 原始论文/预印本。没有本地服务运行、性能测量或论文复现。

## 静态检查

- 全文复读后保留 4.0–4.25 共 26 个主章节段落，目录目标未改。
- 交付扫描：811 行，76 个标题，35 个链接；本地链接全部存在。
- Mermaid 与教学文本围栏各成对；正文没有公式块或行内数学定界符。
- `git diff --check` 覆盖第三、第四章，未发现空白错误。
- 未进行目标读者试读或本地引擎压测，静态检查不代表读者理解效果和容量验证。
