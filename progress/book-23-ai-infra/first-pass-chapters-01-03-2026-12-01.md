# 第23册首轮逐章修订记录（第1–3章）

- 日期：2026-12-01。
- 用户范围：先完整完成第23册，再开始第24册；本轮不得读取 progress/，忽略 PDF。
- 当前状态：第23册仅完成第1–3章首轮修订，整册尚未完成；第4–63章、6篇综合导读、简介和目录仍需逐项审阅。完成第23册前不继续处理第24册正文或导航。

## 已完成

1. **第1章 AI Infra 总览**：重写为训练作业与在线推理请求的资源路径、基础设施层次、运行闭环、故障定位和本册阅读路线；移除通用审计评分与大型 toy demo。研究记录为 `research/book-23-ai-infra/book23-ai-infra-foundations-2026-12-01.md`，章节结构稿为 `写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/01-ai-infra总览.md`。
2. **第2章 AI Infra、MLOps、LLMOps、Platform Engineering 的边界**：完整阅读原稿后重写，以工作、交付物、责任交接、故障证据和接口契约解释边界；移除人为覆盖率阈值与审计 demo。新增研究记录 `research/book-23-ai-infra/book23-platform-roles-2026-12-01.md` 及结构稿 `写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/02-ai-infra-mlops-llmops-platform-engineering的边界.md`。
3. **第3章 GPU、NPU、TPU 与 AI 加速器基础**：完整阅读原稿后重写，区分产品名称和抽象层级，保留有单位和适用边界的 Roofline 上限公式，按训练/推理工作负载比较指标；移除单一阈值审计、大型容量演示和固定厂商结论。新增研究记录 `research/book-23-ai-infra/book23-accelerators-2026-12-01.md` 及结构稿 `写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/03-gpu-npu-tpu与ai加速器基础.md`。

## 证据与校验

- 第1章依据 AI Infrastructure 课程、Kubernetes/Slurm GPU 资源接口、DCGM、OpenTelemetry 和 MLflow 官方资料修订。
- 第2章依据 Google Cloud MLOps、CNCF Platforms White Paper、MLflow GenAI 与 OpenTelemetry 官方文档修订；组织归属保留为依团队接口而定。
- 第3章依据 NVIDIA CUDA/Nsight、Google TPU、Intel AI hardware、AMD ROCm、PyTorch/Hugging Face 内存资料和 Berkeley/Stanford 教学材料修订；未运行硬件 benchmark。
- 第2、3章正文已完整复读；本轮没有保留可执行代码块，不需要运行代码。尚未对本轮所有改动执行 `git diff --check`。
- 未读取 progress/ 内任何既有文件；未打开或构建 PDF。

## 后续

按第23册目录顺序，从第4章显存与互联继续；每章完整阅读现稿、核实研究证据、更新对应结构稿和正文，并按需同步目录/简介。第23册全部 Markdown 内容与导航审阅完成后，再开始第24册。
