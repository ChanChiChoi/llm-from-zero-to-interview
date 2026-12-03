# 第二十四册：教学型推理项目源码路线证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 44–46 章；支持 nano-vLLM、tiny-llm、mini-SGLang 的学习目标和源码阅读路线。
- 这些仓库是教学与研究入口，不作为生产框架功能、性能或可靠性的证据。README 和主分支内容可能快速变化，具体练习应固定 commit。

## 可支持的正文判断

1. nano-vLLM README 以轻量 serving 实现为学习对象，展示请求/sequence、scheduler、block manager、model runner 等模块以及若干优化主题；代码规模和 benchmark 结果均绑定具体快照和环境。
2. tiny-llm 是课程型项目，覆盖范围已不止基本 serving 概念；课程随版本包含 MLX/Qwen、kernel、Mini vLLM、paged KV、speculative decoding 和 bounded agent loop 等内容。不能继续把它描述为单一简化 vLLM 源码。
3. mini-SGLang 是轻量教学 runtime，旨在用较少代码呈现 Radix Cache、chunked prefill、overlap scheduling、TP 或 kernel 等概念；依赖平台与覆盖范围仍受仓库当前状态限制。
4. 教学项目适合用来追踪一条请求并形成局部实现练习；省略的并发、安全、故障隔离、模型适配和部署保障必须单独列出。

## 来源与用途

| 来源 | 机构/版本 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) | 官方仓库 main，检索于 2026-12-02 | README 所列模块、优化主题和实验入口 | README benchmark 是单一配置，不代表行业排名 |
| [tiny-llm](https://github.com/skyzh/tiny-llm) | 官方仓库 main，检索于 2026-12-02 | 课程现有模块与学习路线 | 课程仓库随教学更新；固定快照后再写操作步骤 |
| [mini-SGLang](https://github.com/sgl-project/mini-sglang) | 官方仓库 main，检索于 2026-12-02 | 精简 Runtime 的模块覆盖与环境依赖 | 不代表 SGLang 完整实现或生产就绪 |
| [vLLM benchmarking CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM latest 文档 | 说明生产 benchmark 需要固定模型、请求和测量口径 | 工具文档不替代独立实验设计 |

## 未验证事项

- 未在本地 checkout 这些项目，也未运行其代码或 benchmark。
- 未锁定某个 commit 的文件行号、依赖版本或性能数字。
- 教学项目之间不能按 README 中不同机器的数字直接排名。
