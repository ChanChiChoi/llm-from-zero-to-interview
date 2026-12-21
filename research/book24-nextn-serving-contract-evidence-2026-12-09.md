# 第 63 章 NEXTN 与 serving 契约研究记录

检索日期：2026-12-09。此记录只保留正文使用的实现与文档证据；`main`、`latest` 等入口会变化，复核部署行为时应固定 runtime 版本或 commit。

## 主要发现

1. DeepInfer 当前 `main` 将 `DEEPINFER_USE_NEXTN_DECODE` 定义为该实现的推测宽度控制，默认值为 5，显式设为 0 可关闭；定义还说明运行宽度会受配置约束。仓库示例说明它由环境变量覆盖，并非仅凭模型名称推断。它是 DeepInfer 自己的控制项，不能直接当成通用 NEXTN 标准。
2. SGLang 文档将 `NEXTN` 列为 speculative algorithm 选择项。当前源码将 `NEXTN`/`EAGLE` 解析到 EAGLE；识别到特定 Gemma 4 assistant draft 时，`NEXTN`/`EAGLE` 会解析到 `FROZEN_KV_MTP`，而 EAGLE3 对该 draft 会被拒绝。由此不能仅看配置字符串判断最终 worker 或模型路径。
3. SGLang Ascend 参数调优文档把 `NEXTN` 与带有原生 MTP head 的模型关联，并要求启用 speculative decoding 后检查准确性。该页是 Ascend 硬件配置指南，配置建议不能直接推广到全部硬件和 release。
4. SGLang 文档建议观察 `accept len`/`accept rate`，同时指出高并发时验证开销可能抵消收益。接受率或某一个请求的 tokens/s 都不足以证明线上收益；需要固定工作负载并观察时延、吞吐、资源与正确性。
5. Serving 层的“候选对象字段”在本章作为跨实现设计检查单，不宣称各框架都有同名统一 API。候选提交、状态回滚、grammar/tool side-effect 安全属于应验证的系统不变量，实际恢复接口以 runtime 实现为准。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [DeepInfer `environ.py`](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/environ.py) | MTP 环境变量定义 | 默认值、关闭值和实现专用控制面 | `main` 可变；以部署 commit 为准 |
| [DeepInfer examples README](https://github.com/deepseek-ai/DeepInfer/blob/main/examples/README.md) | benchmark 入口和 NEXTN 环境变量说明 | 示例配置如何覆盖 NEXTN，官方示例的使用语境 | DeepInfer 自有示例；不是独立性能复现 |
| [SGLang speculative decoding 文档](https://docs.sglang.ai/advanced_features/speculative_decoding.html) | 参数、算法选择和使用说明 | SGLang 的配置入口与算法说明 | `latest` 文档会更新，需绑定 runtime 版本 |
| [SGLang speculative hook 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/speculative_hook.py) | CLI 名称解析与 Gemma 4 draft 分支 | 当前 `main` 中别名解析的条件分支 | 源码只说明该 commit 的实际行为，不是跨框架语义 |
| [SGLang Ascend 参数调优文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx) | NEXTN、MTP 以及 accept 指标 | 该平台文档的模型适用说明和检查项 | Ascend 平台指南，不外推为通用默认值 |

## 未验证边界

- 未在本机安装 DeepInfer 或 SGLang；未启动推理服务、执行 benchmark、测试工具调用或检查线上 rollback。
- 未从 `main` 分支推出任一固定 release 的默认配置；正文将命令名和环境变量都明确绑定到来源与版本。
- serving adapter 的字段清单是工程评审建议，不应误写成现有 runtime 的固定 wire schema。
