# 第 64 章 DSpark：附加推测模块如何接入 Serving

## 中心思想与范围

本章把基础 target、候选模块和 serving engine 分开讨论，重点是 artifact 身份、验证路径、状态安全、性能分母和可回退部署。DeepSeek 的 [DSpark 论文](https://arxiv.org/abs/2607.05147)、[DeepSpec 仓库](https://github.com/deepseek-ai/DeepSpec) 与 [DeepSeek-V4-Flash-DSpark 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) 支持不同层面的判断，不能互相替代。

## 结构与知识范围

### 64.0 本章范围与证据

本章把基础 target、候选模块和 serving engine 分开讨论，重点是 artifact 身份、验证路径、状态安全、性能分母和可回退部署。DeepSeek 的 [DSpark 论文](https://arxiv.org/abs/2607.05147)、[DeepSpec 仓库](https://github.com/deepseek-ai/DeepSpec) 与 [DeepSeek-V4-Flash-DSpark 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) 支持不同层面的判断，不能互相替代。

### 64.1 区分 base model、DSpark 与 engine

DSpark 在相关资料中作为推测解码附加路径出现。Base target 决定最终验证分布；DSpark 模块产生或组织候选；engine 管理调度、KV/cache、stream、usage 和 fallback。

### 64.2 已公开证据能说明什么

[DSpark 论文](https://arxiv.org/abs/2607.05147)介绍带 confidence scheduling 的 speculative generation 路线及论文评测；[DeepSpec](https://github.com/deepseek-ai/DeepSpec)公开训练/评估相关代码；[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)提供特定模型与附加模块的使用说明。

### 64.3 请求处理路径

模块异常时，尚未验证的候选可丢弃；已经提交的 token 要保留。普通 target-only decode 是可能的回退路径，但能否热切换取决于 runtime 的状态接口。

### 64.4 Artifact 与兼容清单

发布记录至少绑定 base model revision、DSpark/module revision、tokenizer/template、dtype/quantization、position/cache schema、engine release、目标硬件和模型卡中的启动方式。checksum 和模型文件存在只能证明 artifact identity，不证明语义兼容。

### 64.5 状态事务与外部副作用

候选、target logits、临时 KV 与 committed state 应由清楚的模块负责。target 接受前，候选不属于正式输出；被拒绝的 token 不能进入 KV、usage 或 stream。

### 64.6 健康检查与启动条件

启动阶段核对 artifact checksum、模型/模块 revision、dtype、shape、tokenizer/template、position 与 engine ABI。之后运行普通文本与结构化请求的短回放，检查 accepted prefix、stop reason、stream event 和资源清理。

### 64.7 成本模型与正确分母

R 为实际候选轮数。减少验证轮数不保证降低总请求时延；候选开销、临时显存引发的抢占或回退都可能抵消收益。

### 64.8 评测与性能报告

与 target-only 路径在相同模型、硬件、batch、采样、输入/输出长度和任务集下对照。报告候选/接受分布、target calls、draft 与 verify 时间、TTFT、TPOT、p99、峰值显存、错误率、fallback 和任务成功成本。

### 64.9 灰度、关闭与回滚

先离线 replay，再 shadow，然后低比例 canary。Shadow 只做计算与比较，不发送正式 stream、不执行工具副作用。

### 64.10 常见误区

本节围绕“常见误区”梳理：把 DSpark 当作新基础模型或只改一个通用配置开关；将论文/模型卡报告的 speedup 当作任意环境的保证；以文件可加载替代候选正确性和 target 验证；让未验证的工具候选产生外部副作用。

### 64.11 面试回答与练习

回答“如何接入附加推测模块”时，依次说明 artifact 配对、target verification、状态提交与清理、同条件测量和可回退灰度。练习：做一张 DSpark evidence matrix；设计中途拒绝、OOM 与取消回放；解释模型卡可支持与不能支持的结论。

### 64.12 本章小结

附加推测模块的工程重点是身份、兼容、验证、状态事务和回退。DSpark 的公开论文、代码和模型卡给出不同层次的证据；能否获益仍要在目标 runtime、硬件与 workload 上独立验证。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-speculation-and-protocol-evidence-2026-12-02.md)。
