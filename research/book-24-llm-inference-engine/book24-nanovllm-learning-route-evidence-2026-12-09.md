# nano-vLLM 学习路线：研究证据记录

检索日期：2026-12-09。项目仓库的 `main` 分支会变化；本章按检索日能看到的官方仓库和源码组织概念，学习时应固定自己的 commit 并记录环境。

## 1. 项目定位与 README 声明的范围

- 来源：[GeeeekExplorer/nano-vllm 官方仓库](https://github.com/GeeeekExplorer/nano-vllm)；[README](https://github.com/GeeeekExplorer/nano-vllm/blob/main/README.md)；[Releases 页面](https://github.com/GeeeekExplorer/nano-vllm/releases)。
- 证据：README 将项目描述为从头实现的轻量 vLLM inference engine，介绍 offline inference、易读代码，并将 prefix caching、tensor parallelism、Torch compilation 和 CUDA graph 列为项目功能。GitHub Releases 页面在检索时没有正式 release。
- 边界：README 的性能比较只对应它列出的特定硬件、模型和 workload；README 与 `main` 会更新。不能将其 benchmark 外推为生产级 vLLM 对比，也不能将“有某优化”视为生产成熟度的证明。
- 本章用途：说明项目适合从小型代码阅读推理 engine 骨架；提醒读者 pin commit、记录模型/依赖/硬件，实际支持范围以所固定代码为准。

## 2. 当前仓库模块目录

- 来源：[官方 `nanovllm/engine` 目录](https://github.com/GeeeekExplorer/nano-vllm/tree/main/nanovllm/engine)；[官方 `example.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/example.py)。
- 证据：当前目录能看到 `llm_engine.py`、`scheduler.py`、`sequence.py`、`block_manager.py`、`model_runner.py`；示例通过 `LLM` 和 `SamplingParams` 调用 `generate`。
- 边界：文件列表和函数实现会随 commit 变化。学习路线不应依赖永久不变的行号、函数签名或“总是先执行某模块”的假设。
- 本章用途：提供代码入口，再让读者在自己 pin 的源码里验证实际调用路径。

## 3. 小型 scheduler 与 block manager 的教学价值

- 来源：[官方 scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py)；[官方 block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py)；[官方 sequence.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/sequence.py)。
- 证据：这些文件将请求序列、waiting/running 调度、KV block 分配和映射等机制放在容易阅读的源码边界中，适合沿一次请求追踪数据变化。
- 边界：教学项目的调度策略和边界处理不等于生产实现；遇到代码疑问时应先按当前源码的调用顺序验证，不要单凭文件名或 issue 讨论猜测行为。
- 本章用途：指导读者通过调用路径、状态变化和指标理解机制，而非背诵内部字段名。

## 4. 本章表述约束

1. 只把当前仓库的可变目录和 README 当作学习入口，不承诺永久固定的实现布局。
2. 不把 README 的单机 benchmark 数字用作生产能力或框架优劣结论。
3. 区分“理解核心概念的教学项目”和“处理生产流量的 serving runtime”。
4. 涉及 Prefix Cache、TP、CUDA Graph 等功能时，先检查 pin 的 commit 是否具备该实现，再按对应代码解释。
