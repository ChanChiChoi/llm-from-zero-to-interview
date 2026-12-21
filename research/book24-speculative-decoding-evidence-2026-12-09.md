# 推测解码正文研究证据：SGLang serving 路径

- 研究日期：2026-12-09
- 研究范围：核对推测解码的 draft/verify/accept 机制、输出分布保证、SGLang v1.0.0 的公开路径与约束、接受率指标、实际成本与适用边界；寻找适合初学者的机制讲解材料。
- 检索入口：SGLang 官方文档与发布说明、原始论文、SGLang 团队工程文章、课程讲义和实现分析文章。搜索词包括 SGLang speculative decoding、EAGLE/MTP/NGRAM/DFLASH、adaptive speculative decoding、accept length/accept rate、draft verify rejection sampling。

## 可支持的正文主张

| 主张 | 来源及证据 | 边界 |
| --- | --- | --- |
| 推测解码先由 draft 提出多个后续 token，再由 target 一次处理候选位置；候选从左向右接受，拒绝时按目标分布纠正；若候选全部接受，可使用额外位置的 target 结果 | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)；[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) 描述并证明 modified rejection sampling 的分布保持性质 | 该保证属于符合方法条件的采样与纠错算法；不能推广到所有放宽接受、近似验证或任意 draft/verify 组合。论文加速数字限于各自模型、硬件、任务和实现 |
| EAGLE/EAGLE2 与 EAGLE3 的候选表示不同：EAGLE 在 target 特征层做自回归 draft，EAGLE2 在上下文相关 draft tree 上扩展，EAGLE3 改为 token 预测并融合 target 多层特征 | [EAGLE](https://arxiv.org/abs/2401.15077)、[EAGLE-2](https://arxiv.org/abs/2406.16858)、[EAGLE-3](https://arxiv.org/abs/2503.01840) 原始论文 | 论文描述算法设计；具体 SGLang checkpoint、接口和支持矩阵仍需按 release 核对 |
| SGLang v1.0.0 文档覆盖 EAGLE/EAGLE3、MTP、UNO、DFLASH、STANDALONE、NGRAM 与 overlap scheduler 等路径；不同路径使用的 draft source、checkpoint 和约束不同 | [SGLang v1.0.0 speculative decoding 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx) | 文档各章节和参数表对 algorithm 名称的列举并不完全一致；具体支持取决于 release、模型、GPU、backend、并行配置与模型 recipe。部署应核对该环境的 launch_server --help 和启动结果 |
| v1.0.0 的 adaptive speculative decoding 只说明适用于 EAGLE/EAGLE3 与 topk=1；不满足条件时回退静态设置；步数过多会浪费 draft 工作，高 batch 下浪费成本会放大 | [SGLang v1.0.0 adaptive speculative decoding 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) | 这是特定 release 文档中的支持矩阵，不代表后续版本或其他算法的范围 |
| SGLang v1.0.0 的 spec_accept_length 定义为每次前向的平均接受长度，包含 accepted drafts 和 bonus token；spec_accept_rate 定义为 batch 中 accepted drafts / proposed drafts | [SGLang v1.0.0 metrics collector](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py) | 指标名称、label、采样窗口可能随版本变化；这两个量都不能单独证明端到端性能收益 |
| DSPARK 是置信度驱动的推测路线，团队文章描述块候选生成与可变验证窗口；其收益和成本受 batch、验证窗口、模型、硬件与实现影响 | [SGLang Team: DSpark in SGLang](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/)；[SGLang releases](https://github.com/sgl-project/sglang/releases) | 文章披露的是对应模型和硬件上的实现及实验条件，不是任意模型的通用加速保证。部分 release 或参数文档与主功能文档列出的算法不同，需以目标版本为准 |
| 推测解码的净收益需同时计算接受情况、draft/verify 额外工作和请求并发，候选更宽或验证更多位置不必然更快 | SGLang Team 的 DSpark 工程文章说明负载增大时固定 speculative 宽度的验证成本可能侵蚀收益；[Inside SGLang](https://terrytang.dev/writing/inside-sglang) 讨论大 batch 下更大的 draft tree 会增加 verify 工作和内存 | 团队文章与工程分析用于解释特定实现/观察；具体服务仍须用同一请求集、并发与部署条件重测 |
| 初学者可先理解 decode 的顺序依赖，再跟踪 Draft、Verify、Accept 和拒绝后的补样本，之后讨论加速成本 | [Harvard MaDSys LLM Serving 课程讲义](https://cs2680.seas.harvard.edu/slides/12_llm_serving_spec_decoding.pdf) 的组织顺序依次覆盖 decode 瓶颈、候选验证、拒绝采样和系统成本 | 讲义服务于教学组织，不直接支持 SGLang 版本行为或通用性能数字 |

## 关键技术口径

1. “保持 target 输出”应说成条件化保证：标准 stochastic speculative sampling 在 target/draft 概率分布对应、采用规定的接受与残差纠正规则时，保持目标分布；这不是每次随机运行的逐字复现。
2. Greedy 推理的正确性要按具体验证算法解释：target 的确定选择必须成为正式 token，不能仅靠候选通过比例推断。
3. 接受长度与接受率分母不同。SGLang v1.0.0 的接受长度还计入 bonus token；接受率只比较 accepted drafts 和 proposed drafts。
4. 性能结论区分单请求 TPOT/ITL、聚合 output tokens/s、p95/p99、TTFT、显存与排队。短输出或 prefill/queue 主导的请求不一定受益。
5. Draft source、CLI 名称和算法实现不是同一层。NEXTN 的别名用法、MTP 接入参数和模型 support 都应以固定版本文档及模型 recipe 确认。
6. DSpark 的作者工程文章报告特定模型/硬件/并发的测量方法；正文只据此说明机制和实验设计，不泛化其 benchmark 数值。

## 检索记录

- 日期：2026-12-09
- 平台：SGLang GitHub 文档/源码与 releases、arXiv、LMSYS 官方博客、Harvard MaDSys 课程讲义、工程分析文章。
- 重点检索：SGLang speculative decoding docs EAGLE3 MTP DFLASH NGRAM adaptive；SGLang metrics spec_accept_length spec_accept_rate；SGLang DSpark engineering; speculative decoding exact sampling distribution; beginner draft verify accept lecture.
- 证据状态：主要机制由原始论文与指定版本官方文档支持；支持矩阵和性能是版本/配置相关；教学顺序来自课程讲义；未进行本地 benchmark 或模型推理复现。

