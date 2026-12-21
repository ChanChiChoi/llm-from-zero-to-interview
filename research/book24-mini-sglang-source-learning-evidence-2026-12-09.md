# mini-SGLang 源码学习路线证据记录（2026-12-09）

## 证据范围

本记录整理 2026-12-09 检索到的 sgl-project 官方 mini-SGLang 仓库、架构文档、功能清单和源码入口。仓库链接指向 main，属于可变分支；本记录不能替代使用者对本地 commit 的核验，也不代表本地安装、运行或性能测试。

## 当前公开架构

官方结构文档将 mini-SGLang 描述为多进程系统，列出 API Server、Tokenizer Worker、Detokenizer Worker 和 Scheduler Worker。多 GPU 配置下，每个 TP rank 有 Scheduler Worker。文档描述进程控制消息通过 ZMQ 传递，GPU 间张量通信通过 torch.distributed/NCCL 完成。请求路径为 API 接收、tokenize、rank 0 接收并向其他 scheduler 分发、各 rank 调度并调用本地 Engine、rank 0 汇集输出、detokenize 后交给 API 流式返回。

结构文档还列出主要 Python 模块职责：core（Req、Batch、Context、SamplingParams）、distributed、layers、models、attention、kvcache、engine、message、scheduler、server、tokenizer、llm、kernel、benchmark。模块清单可作为阅读入口；具体文件和对象仍应按实际 commit 核实。

来源：
- [mini-SGLang 结构文档](https://github.com/sgl-project/mini-sglang/blob/main/docs/structures.md)
- [mini-SGLang Python 源码目录](https://github.com/sgl-project/mini-sglang/tree/main/python/minisgl)

## 功能和运行边界

README 自述约 5,000 行 Python，列举 Radix Cache、Chunked Prefill、Overlap Scheduling、Tensor Parallelism 和优化 kernel。该规模数字来自项目 README，随仓库变化，不是独立行数审计。

截至检索日期，README 声明项目面向 Linux（x86_64/aarch64），并依赖 Linux/CUDA 相关组件；启动示例使用 Qwen/Qwen3-0.6B，可通过 python -m minisgl 启动服务。特性文档还列出 OpenAI-compatible chat endpoint、TP、chunked prefill、prefill/decode attention backends、CUDA graph、Radix Cache 与 overlap scheduling。文档中的启动方式、默认开关和模型支持会变化；教程应引导读者先查检出的版本，而非把当前 README 写成稳定接口。

README 的性能示例附有具体 H200、模型规模、请求数与长度等条件。这些配置仅说明项目给出的测试环境，不支持跨硬件或跨负载的一般性能结论。本轮正文没有复述 README 的性能数字，也没有运行服务或 benchmark。

来源：
- [mini-SGLang README](https://github.com/sgl-project/mini-sglang)
- [mini-SGLang 功能清单](https://github.com/sgl-project/mini-sglang/blob/main/docs/features.md)

## Radix Cache 实现线索

官方结构文档称 minisgl.kvcache 包含 KV cache pool / manager 接口及 MHAKVCache、NaiveCacheManager、RadixCacheManager。当前 radix_cache.py 以 token ID 相关 key 走树；匹配和插入会遵循 page_size 对齐，节点有引用保护，只有可驱逐节点可进入驱逐流程。scheduler/cache.py 将 prefix cache 与 free slots、page table 连接；其当前 match_req 对输入 token 切片后发起 prefix match，allocate_paged 再按页映射。

因此正文可用“共同 token 前缀可能减少重复 prefill”解释价值，但必须说明页对齐、资源是否仍保留、引用保护和当前配置会限制命中。不能把共享自然语言文本直接等同于相同 token ID，也不能将 cache hit 本身当成整体性能提升。具体内部行为随 commit 复查。

来源：
- [Radix cache 源码](https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/kvcache/radix_cache.py)
- [调度侧 cache manager 源码](https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/scheduler/cache.py)

## 结构化输出与工具调用的证据边界

当前 mini-SGLang 功能文档列出的能力清单没有据此证明 structured output 或 tool parser 的完整实现。此“未在文档清单中确认”不能推导为“确定不支持”；需继续查对应 commit 的 API schema、采样参数、生成执行和状态清理路径。教学正文应把它们写成版本核验任务，不因完整 SGLang 文档存在相关功能就推断 mini-SGLang 同样实现。

完整 SGLang 的官方文档提供结构化输出与工具解析入口，可用于两个项目之间的职责比较，不能支持 mini-SGLang 的功能主张。

来源：
- [mini-SGLang 功能清单](https://github.com/sgl-project/mini-sglang/blob/main/docs/features.md)
- [SGLang structured outputs 文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs.mdx)
- [SGLang tool parser 文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/tool_parser.mdx)

## 未验证边界

- 未在本地安装或启动 mini-SGLang。
- 未检查本地 GPU、CUDA、模型权重或当前公开 main 的具体 commit hash。
- 未运行功能测试、服务负载测试或 benchmark。
- 所有实现描述均为官方文档/源码的 source-backed 阅读，不是 local-demo。
