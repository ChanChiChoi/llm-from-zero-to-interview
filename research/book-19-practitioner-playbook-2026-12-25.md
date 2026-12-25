# 第十九册 实战宝典：2026-12-25 资料复核

复核日期：2026-12-25。用途：在 2026-12-04/07 各章证据与 beginner-practical refinement 基础上，补充核对 OpenTelemetry GenAI 可观测性资料，并汇总本册已引用的 2026 研究/官方文档边界。本轮未运行代码、模型或基准，未逐条在线复核全部外链。

## 1. OpenTelemetry GenAI 语义约定（2026-12-25 复核）

- OpenTelemetry 官方页面 https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/ 已提示 GenAI 语义约定迁移至独立仓库 open-telemetry/semantic-conventions-genai。
- 仓库 README（2026-12-25 访问）：https://github.com/open-telemetry/semantic-conventions-genai 说明该仓库覆盖 GenAI 客户端、MCP 与 provider-specific conventions（如 OpenAI）的 spans/metrics/events，扩展核心语义约定并使用 Weaver 管理依赖；发布对应 semconv-genai-dev/X.Y.Z-dev 形式的开发 schema URL，文档与 YAML model 在 docs/model 目录。GenAI spans 文档说明内容（指令/输入/输出/工具等）是显式选择采集的敏感遥测，不能默认全量记录。
- 检索到的 agent spans 规范（v1.36.0/之前版本说明）显示默认不静默更改已发出约定版本，并以 OTEL_SEMCONV_STABILITY_OPT_IN 选择输出最新实验约定或旧版本；具体字段、事件和稳定级别随版本/平台变化。
- 正文第 1 章 1.10 的 OpenTelemetry 段落已补充独立仓库、schema URL 与 opt-in 版本迁移边界；第 10 章关于默认不采集内容、脱敏 fail-closed 与 trace 的表述保留原条件，不把字段名当成稳定标准。

## 2. 既有 2026 研究/官方来源（保留）

- 第 2 章：ICLR 2026 污染检测研究（RL/推理链下检测器信号可被改变）、DebugLM（EMNLP 2026，来源标签与工程血缘不是因果归因）、Datasheets for Datasets。
- 第 3 章：ACL 2026 tokenizer 研究覆盖约 200 个模型、9 种语言，未发现单一内在 tokenizer 指标稳定预测下游；Transformers v5.24.0 chat template 文档。
- 第 4/5 章：PyTorch 2.15 anomaly detection、AMP/GradScaler、clip_grad_norm_、DDP/FSDP/DCP/torchrun 文档；NCCL flight recorder/env 与分布式调试文档；Chen 等 2026 输出头有限精度预印本（arXiv:2610.38277，特定模型/实验条件）。
- 第 6 章：TRL v1.19.0 assistant-only loss 文档；ICLR 2026 HUMAINE 偏好群体差异、Flattery/Fluff/Fog 偏好偏差研究；具体数字只适用于论文样本。
- 第 7 章：Kumar 等 AACL 2026 LLM judge 可靠性审计（六 judge、四 benchmark、位置/顺序/提示条件，51% 只对应一个 judge 与数据设置）；ICLR 2026 污染检测脆弱性；Wilson 区间（NIST 手册）。
- 第 8 章：JITServe NSDI 2026 服务目标分类、vLLM v0.34.0 benchmark/metrics/prefix-cache/安全文档、PagedAttention 论文。
- 第 9/10 章：USENIX Security 2026 retrieval barrier/间接注入研究、OWASP GenAI Top 10 2026、RAG-Safety-Bench（EMNLP 2026）、OWASP Transaction Authorization、OpenAI Agents SDK tracing、2026 小型开源 Agent 静态注入预印本（arXiv:2610.23254）、Agentic CLEAR（ACL 2026 demo）。
- 第 11/12 章：OpenAI 图像 detail 文档（2026-12-04 快照）、NIST AI RMF/600-1、OWASP/数据合规框架及本册各章已记录的中国/欧盟/美国规则入口。

## 3. 使用边界

- 上述研究、官方文档、benchmark 数字与供应商说明绑定模型/数据/版本/硬件/提示/预算；本轮未独立复现，不能外推为目标系统性能、根因概率或合规认证。
- 正文教学数值、合成账本、日志/代码片段按原注释区分已验证/静态审阅/未运行；法规与行业结论不替代法务/专业意见。本轮未做 GitHub/PDF 渲染、外链全量在线打开或 PDF 重建。
