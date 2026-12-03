# 第四章：大模型推理平台工程

## 中心思想与范围

推理平台把模型执行、请求调度、协议、工具、版本、容量与运行治理接成一条服务路径。本章聚焦服务平台必须兑现的请求状态和验收契约；推理 runtime 内部的 kernel、batch scheduler 与 KV allocator 由第二十四册深入。

## 结构与知识范围

### 4.1 从模型调用到在线服务

沿途每个边界都可能改变行为。例如模板变化会改变输入 token；请求数相同不代表资源需求相同；工具调用失败后盲目重试可能重复副作用。

### 4.2 延迟指标要对应用户看到的阶段

$$ T_{\mathrm{e2e}} =T_{\mathrm{queue}}+T_{\mathrm{prefill}}+T_{\mathrm{decode}} +T_{\mathrm{tool}}+T_{\mathrm{postprocess}}. $$

### 4.3 请求状态与三个运行预算

服务端要区分 waiting、admitted、prefill、decoding、waiting-for-tool、verifying、streaming、completed、cancelled 和 failed 等状态。每个状态记录 owner、model revision、deadline、逻辑 token 位置、状态句柄、已提交事件和重试次数。

### 4.4 调度、批处理与公平

调度器按 workload、token 预算、状态容量、优先级和服务目标选择接纳、排队、切块、抢占、降级或拒绝。短交互请求与长上下文请求混在同一队列时，吞吐和尾延迟会冲突；分池可以隔离 SLO，也会减少共享容量。

### 4.5 路由、缓存与版本契约

路由可考虑质量、延迟、成本、上下文、模态、工具能力、租户和隐私要求。路由记录实际模型快照、tokenizer/template、adapter、量化、runtime、策略版本与降级原因，才能解释线上差异。

### 4.6 流式协议、取消与工具副作用

流式接口定义事件顺序、item/工具参数的完成标记、usage、错误、取消和最终 finish reason。已经提交给客户端的内容不能靠服务端撤回；候选 token 或工具 proposal 在校验/授权前要与正式提交事件区分。

### 4.7 容量估算 Worked example

假设教学负载为每秒20个请求，平均输入4K token、输出500 token。忽略缓存、工具、重试和长度波动时，输入需求约80K token/s，输出需求约10K token/s。

### 4.8 发布、灰度与回滚

release manifest 绑定模型权重、配置、tokenizer、模板、adapter、量化、runtime、工具 schema、安全策略和评估报告。发布先检查加载与协议，再检查任务质量、安全、资源与延迟；灰度期间对比固定 workload 的分桶结果。

### 4.9 故障排查与回放

TTFT 上升时分解队列、长 prompt、prefill 与 gateway；TPOT 上升时看 decode、状态带宽、抢占和 batch；OOM 时看实际 state/block 预算与临时分配；格式错误时看 tokenizer、template、grammar 和 stream event。

### 4.10 Worked example：长文档与只读工具

用户提交一份长文档并要求流式返回有来源支持的结论。gateway 先验证租户与文档权限，再按目标 tokenizer/template 统计输入长度；admission 预留输出预算和请求状态。

### 4.11 上线验收与复习

发布前用相同任务集验证结构化输出、引用、工具权限、usage、TTFT/TPOT、尾延迟、状态回收、取消、断流、重试、N+1、容量和回滚。单个平均值不应覆盖任务质量或危险副作用。

### 4.12 来源与实现边界

本章面向服务平台，不承诺特定模型支持的最大上下文、吞吐或定价。容量结论绑定模型、硬件、runtime、流量和 SLO；引擎内部细节见第二十四册。

## 研究证据记录

本篇涉及的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-platform-guides-evidence-2026-12-02.md)。
