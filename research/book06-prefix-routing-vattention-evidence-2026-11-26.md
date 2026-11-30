# 第六册：前缀路由与 KV 管理证据

检索日期：2026-11-26。问题范围：核验第十四章关于前缀缓存、多副本路由、vAttention 基准的机制与效果边界，并为长代码示例选择便于初学者跟读的呈现方式。使用联网搜索与直接打开来源；检索词包括 `LLM inference prefix-aware routing benchmark`、`vAttention FA2_vAttention decode throughput ASPLOS 2025`、`vLLM automatic prefix caching limits`、`Google technical writing lengthy tricky concept code sample`。

## 新证据

### 多副本中的前缀缓存亲和路由

- **来源：** AWS Machine Learning Blog，[Reduce LLM latency with prefix-aware routing on Amazon SageMaker Inference](https://aws.amazon.com/blogs/machine-learning/reduce-llm-latency-with-prefix-aware-routing-on-amazon-sagemaker-inference/)，2026-09-10，供应商工程/产品基准说明，直接阅读正文的配置、结果及过载处理段。
- **支持：** AWS 比较默认随机路由与其 prefix-aware 路由。公开设置使用 Llama 3.1 70B Instruct、7 台 `ml.p5.48xlarge`、启用前缀缓存的 vLLM；长上下文测试使用持续 $8{,}000$ token 的共享前缀并运行 1 小时，报告 P50 TTFT 下降 71%–77%、P90 下降 33%–37%、缓存命中从约 25% 升至 82%、吞吐增加 15%–16%。ShareGPT 风格可变长度对话运行 30 分钟，报告 P50 TTFT 下降 13%–16%、吞吐增加 1.7%–2.0%。文中报告路由开销为每请求 1.3–1.9 ms；热门前缀目标实例达到并发阈值时会溢出到负载较低实例，保护容量但可能放弃该次缓存亲和性。
- **边界：** 以上数字是 AWS 针对 SageMaker 与其基准配置的供应商自报结果，不代表其他硬件、路由器、模型或输入分布。它支持“路由策略会影响本机前缀缓存的热度”及“需观察负载均衡代价”，不支持把百分比直接当作目标服务的收益预测。

### vAttention 与 PagedAttention 的基准归因

- **来源：** Prabhu et al., [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://doi.org/10.1145/3669940.3707256), ASPLOS 2025；核读 ACM 论文页面及作者公开论文 PDF 的摘要、Figure 8 说明和 §7.3。
- **支持：** vAttention 使用 CUDA 虚拟内存 API 将虚拟地址连续性与物理分配解耦。作者在 Yi-6B（1 张 A100）、Llama-3-8B 和 Yi-34B（各 2 张 A100）上比较多个 attention 后端。Figure 8 报告 FA2_vAttention 与 FA2_Paged 的 decode 吞吐大致持平；两者相对 vLLM 的最高 decode 吞吐比分别达到 1.99×、1.58×、1.53×（模型顺序为 Yi-6B、Llama-3-8B、Yi-34B）。作者的 427 个长上下文离线 trace 请求包含 64K–192K 输入上下文、17–5153 输出 token，平均 prefill/decode token 比约 356；在这些条件下 FA2_vAttention 相对 FA2_Paged 的吞吐比分别为 1.18×、1.15×、1.13×，相对 FI_Paged 分别为 1.19×、1.23×、1.14×。
- **边界：** “相对 vLLM 的最高 1.99×”不是隔离虚拟内存管理贡献的对照；论文明确指出 decode 上 FA2_vAttention 与 FA2_Paged 大致相当，attention kernel 和后端实现也影响差异。数值绑定论文中的 GPU、模型、kernel、请求形态和指标，不能外推为服务总体性能或其他硬件收益。

### 官方文档中的前缀缓存边界

- **来源：** vLLM，[Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)，文档页面注明更新于 2026-11-07；直接阅读简介、示例场景和限制。
- **支持：** APC 为共享前缀复用已计算 KV，减少相同前缀的 prefill；它不减少新输出 token 的 decode 工作量。没有可复用共享前缀，或请求主要耗时在生成较长回答时，不能预期得到相同收益。
- **边界：** 该文档描述 vLLM 当前实现，不代表其他 runtime 或供应商 API 的缓存语义。跨 worker 亲和路由属于部署拓扑问题，不能仅从单 worker APC 文档推导出效果。

### 长代码概念的跟读路径

- **来源：** Google，[Creating sample code](https://developers.google.com/tech-writing/two/sample-code)，官方技术写作课程，直接阅读有关长且难懂概念与代码样例先后顺序的说明。
- **支持：** 课程建议讲解篇幅较长或较难的概念时，先在代码前提供文字说明；代码需要服务于读者任务，并让读者知道如何使用和观察示例。
- **边界：** 这是技术文档写作指南，不是针对大模型部署教材的学习效果实验。本章的代码跟读路线是依据第十四章已有输入、计算、输出设计的编辑选择；未声称已通过目标读者试读或产生已测量的学习收益。

## 用途

资料用于判断在第十四章中补充一个多副本前缀路由案例、收窄 vAttention decode 对比的归因，并把静态诊断代码按输入、资源计算、设计动作、token 账单组织成跟读路径。未据此将作者 benchmark 或供应商结果表述为生产保证。
