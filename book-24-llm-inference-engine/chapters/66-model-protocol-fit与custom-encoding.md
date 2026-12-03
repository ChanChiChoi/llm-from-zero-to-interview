# 第 66 章 Model Protocol Fit：权重能加载，不等于模型能正确服务

## 66.0 本章范围与证据

Model protocol fit 关注模型 artifact、输入编码、运行时状态和外部 API 是否共同保留预期语义。本章讨论 tokenizer/chat template、custom encoding、stream protocol、tool call、usage、cache schema 和发布回滚，不把“HTTP 200”当成兼容证明。

[Transformers chat template 文档](https://huggingface.co/docs/transformers/main/chat_templating)、[tokenizer 文档](https://huggingface.co/docs/transformers/main_classes/tokenizer)和 [vLLM OpenAI-compatible server 文档](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)分别说明当前 API/实现实例；每个模型与 server release 仍需单独核对。

## 66.1 Model protocol fit 的问题

模型服务可能加载权重并返回文本，却在 role marker、停止 token、工具调用、reasoning event、usage 或多模态输入上偏离预期。Model protocol fit 是逐层验证这些契约，而不是一个官方通用兼容等级。

将模型标为 native、adapted 或 unsupported 是本书的工程分类：native 表示使用 runtime 原生路径；adapted 表示存在显式转换并通过相应回归；unsupported 表示拒绝或路由到其他后端。分类要写明版本与支持范围。

## 66.2 五类契约对象

| 对象 | 需要核对 | 失败例子 |
| --- | --- | --- |
| Artifact | 权重/config/tokenizer revision/量化 | 权重可读但 tokenizer 不匹配 |
| Encoding | chat template/special tokens/media markers | role 或 stop token 错位 |
| Runtime state | position/mask/KV/cache schema | 长上下文或 cache 恢复错误 |
| Protocol | response fields/stream/usage/tool id/errors | 客户端丢事件或重复动作 |
| Harness/policy | capability/权限/幂等/回放 | 不支持能力被静默转成文本 |

一层通过不能推出后续层通过。权重加载只覆盖 artifact 的一部分检查。

## 66.3 Tokenizer 与 chat template 是逐 token 契约

相同的消息对象经过不同模板，可能生成不同 role token、assistant prefix、tool marker、BOS/EOS 和 stop 条件。tokenizer revision、normalization 和 special token 也会改变 token id 与输入长度。Transformers 文档说明模板与 tokenizer 的当前接口；具体模型模板要固定到对应 revision。

Golden case 应保存输入 messages、渲染文本、token ids、特殊 token、生成起点、stop ids 和输出 event。比较解码字符串不足以发现内部序列错位。

## 66.4 Custom encoding 的影响

Custom encoding 可能加入自定义 token、媒体占位、reasoning channel、工具边界或压缩表示，因此可能改变词表映射、position、mask、长度统计、grammar、cache key 和 decode round-trip。

在支持域内，编码与解码至少要满足所声明的 round-trip 行为；未知 special token 或不支持的输入应返回明确错误或显式降级。表面上还能输出自然语言，不能证明训练和服务序列一致。

## 66.5 多模态与上下文计量

文本 token 数不足以描述所有多模态输入成本。图像、音频或视频可能经过 processor 转成 patch、chunk 或隐藏表示；具体长度、resize 和占用受模型与 processor 版本影响。

上下文预算应区分模型 native limit、服务 endpoint limit、客户端/harness 窗口、输入预留和最大输出。不能把一个客户端示例配置当作模型固有上限，也不能忽略多模态 processor 产生的额外序列。

## 66.6 API 兼容与事件语义

OpenAI-compatible server 只在其明确支持的 endpoint、字段和行为范围内兼容。核对非流式响应、SSE event 顺序、finish reason、错误码、usage、取消和 tool call id；不同 server 即使接受相同 JSON，也可能不支持相同字段或状态。

兼容矩阵要分别标记原生支持、adapter 转换、降级和不支持。转换规则、丢失的信息以及对客户端的可见变化必须明确。

## 66.7 工具调用需要独立状态

模型生成的 tool call 是一个结构化提议，不是执行授权。解析器应验证字段和 call id；宿主 policy 再检查权限、资源和幂等键；executor 执行后记录回执，最后把结果按模板回灌。

协议回归需要覆盖部分输出、工具拒绝、超时、重复响应与客户端断开。不能把权限拒绝和 schema 格式错误混成同一个“模型失败”。

## 66.8 Cache 与跨版本状态

KV/prefix cache、latent state 和候选模块状态应绑定相容的模型 revision、tokenizer/template、position、dtype、adapter、grammar 与租户边界。相同文本前缀不保证不同模型版本产生相同 hidden 或 cache layout。

版本不兼容时可以排空、重算或禁用共享。cache miss 是性能损失；错误复用则可能导致错误输出或隔离问题。

## 66.9 Golden request 与 conformance 回放

为每个模型准备普通文本、多轮、工具调用、结构化输出、流式、取消、Unicode、长上下文和多模态 placeholder 请求。记录 request hash、渲染模板、token ids、响应/event sequence、usage、finish reason、错误与最终状态。

每次改变模型、tokenizer、template、adapter、runtime 或 cache schema，都重跑受影响的回放。Golden replay 证明给定样例的一致性，不证明模型回答质量相同或覆盖全部请求空间。

## 66.10 Preflight、发布和灰度

在昂贵模型执行前检查 model id/revision、encoding/template、参数、上下文预算、能力矩阵和 cache schema。失败时返回可定位的错误，不静默丢字段或把特殊 token 变成普通文本。

发布顺序可先做离线回放，再做单请求/结构化回归、shadow、低比例 canary 和逐步放量。Shadow 不执行工具副作用，也不把比较结果发给用户。协议错误应先于性能评测处理。

## 66.11 回滚与版本状态

回滚同时恢复匹配的权重、tokenizer、template、encoding、adapter、runtime、cache schema 和路由配置。无法安全迁移的进行中请求应在旧版本完成或从已提交状态重算；不能只切换模型 URL 后继续解释旧 cache。

记录每次发布的变更对象、回放结果和回退原因。能力降级要在 API 响应或运维 trace 中可见。

## 66.12 面试回答与练习

回答“为什么模型能加载却不能正确服务”时，按 artifact、tokenizer/template、runtime state、protocol event、tool/policy 和 harness 逐层排查。

练习：为一个新增模型建立 native/adapted/unsupported 矩阵；设计能检测 template 漂移的 token-level golden case；说明 tool call 被 policy 拒绝后哪些状态保留、哪些副作用不得发生。

## 66.13 本章小结

Model protocol fit 需要证明服务输入、运行状态和输出事件符合声明的协议范围。Custom encoding、cache schema、tool call 和多模态 processor 都会跨越模型与运行时边界；兼容状态必须版本化、可回放并可回滚。
