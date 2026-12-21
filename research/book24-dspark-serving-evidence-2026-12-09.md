# 第 64 章 DSpark serving 接入研究记录

检索日期：2026-12-09。论文、模型卡、训练仓库和推理引擎资料回答的是不同问题；`main`、`latest` 和模型卡会更新，部署结论需固定 artifact revision、engine release 与硬件。

## 主要发现

1. DSpark 论文把方法概括为半自回归 draft 与 confidence-scheduled verification：并行 draft 主干负责大部分候选生成，轻量顺序模块给候选补充 token 间依赖；confidence head 估计候选位置的接受概率，硬件感知调度器根据当前目标验证能力缩短低收益后缀。
2. 论文离线实验与 DeepSeek-V4 线上生产测量不是同一组证据。论文摘要报告其在 DeepSeek-V4 serving、匹配总吞吐的 MTP-1 baseline 下，用户生成速度提高 60%–85%；论文还明确讨论不同 SLA 下的吞吐-交互延迟前沿。该结果是 DeepSeek 自己的模型、引擎和流量条件，不能转成其他部署的预期值。
3. DeepSpec 是训练和评估 draft model 的代码仓库，公开数据准备、draft 实现、训练与 benchmark 流程。仓库标出的 checkpoint 是对应训练设置的产物，并注明其 released checkpoints 由对应 target 的 non-thinking 模式生成；thinking 任务及领域数据可能需要重新训练/微调。代码可支持“训练/评估入口存在”，不能单独证明 production serving 已正确接通。
4. DeepSeek-V4-Flash-DSpark 模型卡明确说明该 artifact 不是新 base model，而是相同 target checkpoint 加附加 speculative decoding module；模型卡给出 vLLM `method=dspark` 配置示例和 4×GB300 部署上下文。启动参数、硬件和 engine 支持应绑定该示例与实际 vLLM release。
5. DeepInfer 官方部署 QA 描述 DSpark 使用 variable-length verification、confidence head 和 throughput-aware scheduling。NVIDIA TensorRT-LLM 当前 DeepSeek-V4 示例对 confidence scheduling 列出具体 target 验证、PP/CP 和功能限制。这些说明不同 runtime 有独立的支持前提和实现边界。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [DSpark 原论文](https://arxiv.org/abs/2607.05147) | 方法、离线实验、DeepSeek-V4 live traffic 部署 | 半自回归候选、confidence scheduling 和作者报告的评测语境 | 作者报告；不可外推到其他模型、硬件或流量 |
| [DeepSpec 官方仓库](https://github.com/deepseek-ai/DeepSpec) | 数据准备、训练、评估、checkpoint 说明 | 开源 draft 训练/评测入口和其 checkpoint 训练条件 | 不等于推理引擎已集成或线上服务通过验证 |
| [DeepSeek-V4-Flash-DSpark 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) | artifact 说明及 vLLM 启动参数 | 特定 DSpark artifact 与 vLLM recipe | 模型卡和 release 会更新；硬件命令不能普遍外推 |
| [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) | variable-length verification、confidence scheduling | DeepSeek 当前推理实现的设计解释 | 仓库主分支语境，不是第三方独立验证 |
| [TensorRT-LLM DeepSeek-V4 示例](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/models/core/deepseek_v4/README.md) | confidence-scheduling 的支持条件和禁用组合 | 目标后端有具体启动约束 | NVIDIA 当前示例/原型的边界，不代表其它后端 |

## 未验证边界

- 未在本机加载 DSpark artifact，未运行 vLLM、DeepInfer、SGLang 或 TensorRT-LLM。
- 未独立复现论文中性能数据，也未评测目标仓库的 serving 吞吐、正确性、grammar/tool call 或状态回滚。
- 本章的 artifact、回滚、工具副作用和 benchmark 清单是工程验收建议；各 runtime 的正式接口和回退机制以固定版本实现为准。
