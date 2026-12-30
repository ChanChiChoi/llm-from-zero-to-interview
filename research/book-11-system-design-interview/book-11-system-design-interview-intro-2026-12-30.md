# 第十一册简介重写：2026-12-30 检索记录

核查日期：2026-12-30。用途：为第十一册简介按书名扩展“大模型系统设计面试”版图收集面试方法、推理/训练平台、Agent/RAG、实时语音/视频、评估/审核、网关/缓存/观测和基础系统信号；不把厂商/博客自报数字当作事实或通用性能保证。

## 检索入口

1. “LLM system design interview requirements estimation architecture tradeoffs scalability”：结果包括面试博客《LLM 推理链路 AI 面试：延迟/吞吐/成本/降级/回归》等，提供 TTFT/TPOT、连续批处理、吞吐/成本/降级/回归/全链路监控等面试信号。
2. “LLM inference serving architecture continuous batching KV cache prefix caching disaggregated prefill decode routing”：结果包括 vLLM 官方文档，提供 PagedAttention/连续批处理/chunked prefill/prefix caching/量化/投机解码/prefill-decode 分离/并行/多 LoRA 等 serving 组件信号。
3. “agent platform system design sandbox permissions durable execution tool calling observability”：结果包括 AgentScope Durable 官方博客，提供持久任务、检查点/恢复、会话回放、执行中插话、独立沙箱异步执行、审批等待、幂等/回执丢失等平台信号。
4. “RAG system design ingestion chunking hybrid retrieval permissions evaluation production”：结果包括 RAGFlow《From RAG 1.0 to RAG 2.0》，提供检索/知识库/企业 RAG 重要性信号；未采用其功能/产品宣称。
5. “realtime voice assistant system design WebRTC streaming ASR TTS barge-in latency”：结果包括 TRTC Conversational AI 页面，提供流式 ASR/TTS、VAD、语义/手动打断、端到端延迟、供应商/MCP 等信号；页面自报延迟/价格等未写入简介。
6. “evaluation platform annotation platform moderation system design LLM observability”：结果包括 METR Hawk（2026-12-17，开源 Agent 评估平台，基于 Inspect 任务/长程 Agent 评测/网页任务运行记录）等，提供评估平台任务/运行/评分/轨迹/trace 信号。
7. “LLM gateway model routing semantic cache cost latency fallback multi-tenant rate limit”：结果包括 LLM Gateway 博客，提供统一 API、路由/failover/缓存/成本/访问控制/观测等信号；未采用其价格数字。
8. “LLM observability tracing evaluation production prompt version feedback guardrails”：结果包括 PromptLayer 页面，提供 prompt 版本/评测/观测/线上 trace/反馈/成本/延迟等平台信号。
9. “video generation service architecture async GPU queue object storage CDN moderation”：结果包括 Video Rendering API workflow 博客，提供异步有状态任务、任务 ID、credits、webhook、交付/状态等长任务流程信号。
10. “system design interview rate limiter load balancer cache queue CAP consistency sharding back of envelope”：结果包括 Cloudflare rate limiting 介绍，提供限流/滥用/API 过度使用信号。
11. “AI safety moderation system human review appeals audit policy classifier latency false positive”：结果包括百度云社区《AI 审核 AI 生成内容》文章，提供审核模型/规则引擎/人工复核/申诉/审计/流式缓冲/策略版本/降级等信号；未采用其代码/产品结论。

## 使用边界

- 以上多为官方文档、厂商博客、社区教程和产品页面；本轮未独立复现其性能/延迟/价格/效果数字，简介只吸收需求和流程维度，不引用具体基准或价格。
- 具体框架能力/默认值/版本/性能仍以本册既有 research/book-11-system-design-interview/ 记录、2026-12-24 研究汇总和正文引用为准；SGLang/llm-d 等文档自报基准只在原条件内使用。
- 系统设计教学负载（QPS、延迟、成本、命中率等）是假设，不是生产观测；安全/隐私/合规/保险等边界只给设计维度，不构成法律意见。

## 2026-12-30 补充联网检索（第2轮）

按用户补充要求“能联网搜索就联网搜索”，在已重写简介基础上补做第二轮检索，重点核对 MCP/AI Gateway、Computer Use 浏览器沙箱、多 Agent 共享记忆、评估/观测平台、KV-aware 推理平台、实时音视频分层架构、特征平台等系统设计主题。

- 检索日期：2026-12-30。
- 检索词：
  - system design interview 2026 AI agent platform architecture durable execution MCP security
  - LLM gateway architecture 2026 prompt caching semantic cache observability multi-tenant
  - computer use browser agent sandbox architecture 2026
  - multi-agent system architecture system design 2026 orchestration memory
  - AI evaluation platform observability trace annotation 2026
  - GPU inference platform autoscaling KV cache aware routing 2026
  - realtime voice video agent architecture WebRTC 2026
  - AI feature platform realtime features training serving consistency system design
- 来源类型与信号：
  - MCP FAQ/文档：MCP 与 REST/GraphQL 对比（AI 上下文、双向上下文、能力协商、宿主授权、JSON-RPC/stdio/HTTP/WebSocket、结构化错误、安全模型），提供 MCP 协议/网关/安全信号；未引用其产品/安全宣称。
  - Higress AI Gateway 页面：统一 LLM/Agent/MCP 能力、MCP Gateway/工具调用治理、模型 API/缓存/多租户等信号；厂商/产品页，未引用其 SLA/价格。
  - Google Cloud Gemini Computer Use 沙箱文档：隔离浏览器、CDP/Playwright、点击/输入/截图、容器化环境等信号；官方文档，未引用其版本细节。
  - 百度云社区多 Agent 文章：Orchestrator+Specialist、共享记忆/持久化知识库、权限/人工审批/审计日志、多 Agent 协作等信号；社区教程，未引用其案例/效果。
  - AI agent observability 工具评测（Braintrust 等）：trace/自动评分/实时监控/反馈闭环/标注/合规等信号；厂商文章，未引用排名/价格。
  - NVIDIA Dynamo 文档：推理引擎之上的分布式系统层（分离式服务、智能路由、跨内存层级 KV cache 管理、扩缩容等）信号；官方文档，未引用性能数字。
  - Google Cloud 实时音视频 AI Agent 参考架构报道：实时媒体网关（WebRTC/WebSockets、回声/打断/视频）、有状态会话编排、异步遥测/模拟通话/人工审核、记忆窗口/压缩、短期令牌/并行安全筛查/水印、成本等信号；媒体报道，未引用具体毫秒/时延数字。
  - MLflow 模型服务基础设施文章：autoscaling/load balancing/health checks/versioning/monitoring、多模型/租户等信号；厂商文档，未引用其产品。
- 补充结论/改动：新增 H07 分布式推理平台控制面与 KV/缓存感知路由；J07 AI Gateway/LLM+MCP 统一网关；L07 MCP/Agent 工具协议与工具治理系统设计；M07 实时音视频 Agent 分层架构；Q07 特征平台/实时特征与训练-服务一致性；V07 Computer Use/浏览器/桌面沙箱平台。新增 3 个判断示例（Gateway/MCP、实时音视频、特征平台），岗位表新增 2 类角色，术语表和阅读路径同步补入；原 A–V 22 组不变，共 138 项。其余来源仅作版图信号，不作为性能/安全/价格/架构标准保证。
