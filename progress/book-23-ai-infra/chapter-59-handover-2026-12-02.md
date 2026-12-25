# 第23册第59章交接记录

## 本次完成

- 重写 AI Infra 面试指南，按答题结构、训练/调度/故障、推理、RAG/Agent、模型发布/评估/观测、成本/安全/SLO、端到端排障和公式卡组织。
- 每个回答明确主线、适用边界或追问方向；新增“经验必须如实描述”的要求，不把设计示例写成生产经历。
- 删除虚构样本构成的 16 个坏回答、准备度覆盖率/评分门槛和大型 Python 自评脚本。
- 精简公式并补全假设，明确 6ND 是粗略训练 FLOPs 估算、KV cache 逻辑总量不等于单设备占用、请求 TPOT 不等于 inter-token latency。

## 文件

- 正文：`book-23-ai-infra/chapters/59-ai-infra面试高频问题与标准回答.md`
- 章节契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/59-ai-infra面试高频问题与标准回答.md`
- 研究记录：`research/book-23-ai-infra/book23-interview-guide-2026-12-02.md`

## 研究依据与边界

- Kubernetes v1.37：Gang Scheduling 核心功能 Beta、默认关闭；Job Workload API 集成标 Alpha、默认关闭。
- Kubernetes Job 重复启动边界支持“训练任务副作用需幂等”的提醒。
- PyTorch distributed debug 能帮助定位 collective mismatch；更详细工具可能增加运行开销，debug HTTP server 为实验性并限可信网络。
- vLLM 当前文档分别定义 TTFT、请求级 TPOT、inter-token latency、排队和 KV 相关指标；不泛化为所有 runtime 的标准名称。
- vLLM Automatic Prefix Caching 依赖 token-identical 前缀、减少 prefill 重算，不直接加速 decode。
- Chinchilla `6ND` 和 PagedAttention 论文用于公式近似边界；未将公式作为生产测量。
- SLO/error-budget 示例依赖 good-event 定义与目标窗口；不存在通用阈值。

## 校验

- 正文与契约的 27 个二级标题逐项一致。
- 公式围栏成对；旧准备度 gate/demo 标记已移除；无本地 Markdown 链接需补目标。
- `git diff --check` 对正文与契约无输出。
- 未构建、检查或编辑 PDF；未读取任何既有 progress 记录。

## 下一步

继续第23册第60章 AI Infra 未来趋势；完成第63章、六篇指南、简介、目录和导航复核后，再开始第24册。
