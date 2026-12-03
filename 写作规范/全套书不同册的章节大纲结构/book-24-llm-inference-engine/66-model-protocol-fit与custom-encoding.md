# 第 66 章 Model Protocol Fit：权重能加载，不等于模型能正确服务

## 中心思想与范围

Model protocol fit 关注模型 artifact、输入编码、运行时状态和外部 API 是否共同保留预期语义。本章讨论 tokenizer/chat template、custom encoding、stream protocol、tool call、usage、cache schema 和发布回滚，不把“HTTP 200”当成兼容证明。

## 结构与知识范围

### 66.0 本章范围与证据

Model protocol fit 关注模型 artifact、输入编码、运行时状态和外部 API 是否共同保留预期语义。本章讨论 tokenizer/chat template、custom encoding、stream protocol、tool call、usage、cache schema 和发布回滚，不把“HTTP 200”当成兼容证明。

### 66.1 Model protocol fit 的问题

模型服务可能加载权重并返回文本，却在 role marker、停止 token、工具调用、reasoning event、usage 或多模态输入上偏离预期。Model protocol fit 是逐层验证这些契约，而不是一个官方通用兼容等级。

### 66.2 五类契约对象

一层通过不能推出后续层通过。权重加载只覆盖 artifact 的一部分检查。

### 66.3 Tokenizer 与 chat template 是逐 token 契约

相同的消息对象经过不同模板，可能生成不同 role token、assistant prefix、tool marker、BOS/EOS 和 stop 条件。tokenizer revision、normalization 和 special token 也会改变 token id 与输入长度。

### 66.4 Custom encoding 的影响

Custom encoding 可能加入自定义 token、媒体占位、reasoning channel、工具边界或压缩表示，因此可能改变词表映射、position、mask、长度统计、grammar、cache key 和 decode round-trip。

### 66.5 多模态与上下文计量

文本 token 数不足以描述所有多模态输入成本。图像、音频或视频可能经过 processor 转成 patch、chunk 或隐藏表示；具体长度、resize 和占用受模型与 processor 版本影响。

### 66.6 API 兼容与事件语义

OpenAI-compatible server 只在其明确支持的 endpoint、字段和行为范围内兼容。核对非流式响应、SSE event 顺序、finish reason、错误码、usage、取消和 tool call id；不同 server 即使接受相同 JSON，也可能不支持相同字段或状态。

### 66.7 工具调用需要独立状态

模型生成的 tool call 是一个结构化提议，不是执行授权。解析器应验证字段和 call id；宿主 policy 再检查权限、资源和幂等键；executor 执行后记录回执，最后把结果按模板回灌。

### 66.8 Cache 与跨版本状态

KV/prefix cache、latent state 和候选模块状态应绑定相容的模型 revision、tokenizer/template、position、dtype、adapter、grammar 与租户边界。相同文本前缀不保证不同模型版本产生相同 hidden 或 cache layout。

### 66.9 Golden request 与 conformance 回放

为每个模型准备普通文本、多轮、工具调用、结构化输出、流式、取消、Unicode、长上下文和多模态 placeholder 请求。记录 request hash、渲染模板、token ids、响应/event sequence、usage、finish reason、错误与最终状态。

### 66.10 Preflight、发布和灰度

在昂贵模型执行前检查 model id/revision、encoding/template、参数、上下文预算、能力矩阵和 cache schema。失败时返回可定位的错误，不静默丢字段或把特殊 token 变成普通文本。

### 66.11 回滚与版本状态

回滚同时恢复匹配的权重、tokenizer、template、encoding、adapter、runtime、cache schema 和路由配置。无法安全迁移的进行中请求应在旧版本完成或从已提交状态重算；不能只切换模型 URL 后继续解释旧 cache。

### 66.12 面试回答与练习

回答“为什么模型能加载却不能正确服务”时，按 artifact、tokenizer/template、runtime state、protocol event、tool/policy 和 harness 逐层排查。

### 66.13 本章小结

Model protocol fit 需要证明服务输入、运行状态和输出事件符合声明的协议范围。Custom encoding、cache schema、tool call 和多模态 processor 都会跨越模型与运行时边界；兼容状态必须版本化、可回放并可回滚。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-speculation-and-protocol-evidence-2026-12-02.md)。
