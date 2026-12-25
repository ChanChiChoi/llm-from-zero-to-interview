# 第 66 章：Model Protocol Fit：权重能加载，不等于模型能正确服务 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 66.0 本章范围与证据

中心思想：一个新模型在服务端启动成功，curl 也收到 HTTP 200，这能证明它接对了吗？不能。服务可能把用户消息套成了错误模板、漏掉生成起始标记、把工具调用当普通文本，或者在流式响应里漏发 usage。

## 66.1 Model protocol fit 的问题

中心思想：想象客户端发送了一条 user message，服务返回了一段流畅文本，但回答把用户消息继续补完了，没有真正开始 assistant response。HTTP 层没有报错，模型也正常生成；问题出在输入模板与模型训练时看到的格式不一致。

## 66.2 五类契约对象

中心思想：可以把一次请求拆成五个需要逐项核对的契约：

## 66.3 Tokenizer 与 chat template 是逐 token 契约

中心思想：客户端通常传的是结构化消息；模型实际读取的是按模型约定拼成的 token 序列。role 标记、消息结束符、assistant 起始位置和 stop token 都会影响模型接下来做什么。

## 66.4 Custom encoding 的影响

中心思想：有些模型不直接使用通用 chat template，而是要求调用专用编码器和解析器。DeepSeek-V4-Flash-DSpark 的模型卡说明该发布不附 Jinja 格式的 chat template，而是提供 `encoding` 目录中的 Python 编码和解析示例。

## 66.5 多模态与上下文计量

中心思想：文字消息的字符数或文本 token 数，不一定等于模型实际处理的全部输入。多模态消息中的 `content` 可能是文本、图片、音频或视频片段的列表；processor 负责媒体预处理、模板和 tokenization。

## 66.6 API 兼容与事件语义

中心思想：“OpenAI-compatible”表示某服务实现了 API 的一部分约定，不自动表示所有 endpoint、字段和行为都一致。以 vLLM 当前文档为例，Chat Completions 需要 text-generation 模型具有 chat template；文档还说明 `user` 参数会被忽略，parallel tool call 的实际返回依赖模型能力。

## 66.7 工具调用需要独立状态

中心思想：模型发出 tool call，表示“我建议调用这个工具”，不是“宿主已授权执行”。把流程拆开：

## 66.8 Cache 与跨版本状态

中心思想：prefix cache、KV cache、latent state 和候选模块状态，只有在相关输入与内部表示兼容时才能复用。缓存键和恢复记录要绑定模型 revision、tokenizer/template、position、dtype、adapter、grammar 及租户隔离信息。

## 66.9 Golden request 与 conformance 回放

中心思想：为模型准备一组固定请求，发布前后按同样方式重放：

## 66.10 Preflight、发布和灰度

中心思想：在启动大模型计算前，先做便宜的 preflight：model id/revision 是否匹配、encoder/template 是否存在、请求字段是否被支持、参数和上下文预算是否合法、cache schema 是否兼容。

## 66.11 回滚与版本状态

中心思想：回滚不是只把 model URL 切回旧值。要恢复一组匹配的权重、tokenizer/processor、template 或 custom encoding、adapter、runtime、cache schema 和路由配置。

## 66.12 面试回答与练习

中心思想：回答“为什么模型权重能加载，却不能正确服务”时，可以这样组织：

## 66.13 本章小结

中心思想：正确服务一个模型，需要让消息编码、模型输入、运行时状态、API 事件和宿主策略共同保持预期语义。chat template/custom encoding、多模态 processor、cache 和 tool call 都跨越组件边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
