# 第 63 章 NEXTN：多 token 候选接口的 serving 契约

## 中心思想与范围

NEXTN 不是跨项目统一的算法规范。本章解释不同模型/运行时如何使用这个名称，并提出候选进入 engine 后需要的公共契约：位置与版本、target 验证、提交/回滚、grammar、调度和回退。

## 结构与知识范围

### 63.0 本章范围与证据

NEXTN 不是跨项目统一的算法规范。本章解释不同模型/运行时如何使用这个名称，并提出候选进入 engine 后需要的公共契约：位置与版本、target 验证、提交/回滚、grammar、调度和回退。

### 63.1 NEXTN 名称的歧义

多 token prediction、MTP、NEXTN、EAGLE 与独立 draft 都可能指向“先提出候选，再由 target 验证”的工作流，但不一定指相同训练目标、候选模块或配置接口。阅读资料时先确认名称来自哪一个模型卡、代码仓库或 runtime release。

### 63.2 DeepInfer 中的 NEXTN 实例

截至 2026-12-02 检索到的 [DeepInfer environ.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/environ.py) 将 DEEPINFER_USE_NEXTN_DECODE 定义为该仓库的候选步数控制，默认值为 5，显式设为 0 可关闭；仓库还公开了 DEEPINFER_ENABLE_MTP_VARLEN 这一 variable-length MTP 开关。

### 63.3 SGLang 中同名参数的语境

SGLang 的官方文档在特定平台配置中把 NEXTN 与内置 MTP/EAGLE 路径关联，并列出 standalone、NGRAM、DFLASH 等其他选择。该文档说明的是对应平台与 release 的参数语义；其他 SGLang 版本和硬件后端需要单独核对。

### 63.4 候选到提交的通用流程

只有提交后的 token 可以推进正式 KV、usage、grammar state 和 stream。候选模块是否并行生成、是否返回概率或是否包含多分支，属于具体实现接口。

### 63.5 候选对象应绑定什么

Serving adapter 至少要能将候选关联到 request id、target revision、candidate revision、tokenizer/template、parent position、token ids、sampling configuration 和临时状态句柄。若实现支持 grammar，还需要能恢复候选分支对应的 grammar state。

### 63.6 Target 验证、grammar 与工具调用

Grammar 状态只能随 accepted prefix 前进。target 拒绝候选时，parser、stream delta 和 usage 都退回到最后提交位置；候选中的工具 JSON 不能触发 executor。

### 63.7 Scheduler 的候选资源

候选路径占用 draft compute、verify workspace、临时 KV 和调度时间。scheduler 应把这些成本与正式 decode、prefill、队列等待和请求优先级一起考虑。

### 63.8 动态窗口与接受长度

窗口调整可参考近期接受长度、验证耗时、队列压力和内存余量，并设置最小样本数、上下限和冷却时间，降低短期波动导致的频繁切换。

### 63.9 能力协商与显式降级

请求进入候选路径前，核对模型 head、tokenizer/template、position/cache、sampling、grammar、streaming 和目标 runtime 是否匹配。能力可以标记为原生支持、经 adapter 支持或不支持；不支持时应拒绝、路由或走明确的 target-only fallback。

### 63.10 Benchmark 与回放

对比 target-only 与候选路径时，固定模型/模板、采样、硬件、请求混合和并发。记录按任务分桶的接受长度、target calls、draft/verify 时间、临时状态、TTFT、TPOT/ITL、p99、显存、错误和 fallback。

### 63.11 面试回答与练习

回答“NEXTN 是什么”时，先说明所指 runtime 与版本，再沿候选、target verify、commit/rollback 说明它在请求路径中的位置。最后列出兼容、资源和性能指标，并指出名称相同不代表算法相同。

### 63.12 本章小结

NEXTN 应作为有来源和版本上下文的候选接口名来读。跨实现可以共享候选验证与状态提交的系统问题，但不能共享未经核对的参数、模型兼容性或 benchmark 结论。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-speculation-and-protocol-evidence-2026-12-02.md)。
