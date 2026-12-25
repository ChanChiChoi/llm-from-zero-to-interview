# 第十二册第5章实战化精修记录

## 精修目标

围绕目录契约中的“追问树与手算答案”，让初学者先看到要解决的问题和一次可追踪的计算，再读一般公式；读者能够在面试中解释概念、核对测量口径、提出验证方案，并讨论部署成本。章节中心仍是 ML 与 LLM 基础面试。

## 本次调整

- 概率链式法则、最大似然、one-hot 交叉熵、KL、perplexity：用 token 条件概率表、两位置概率、真实类别概率和小分布数值先建立对象，再归纳公式。
- 梯度下降、SGD、Adam/AdamW、global batch、bias-variance：补充一步更新、移动统计、batch 规模和多次训练预测的手算过程，随后解释公式变量及成立条件。
- Attention、缩放因子、GQA/MQA、RoPE、Pre-Norm/Post-Norm、LayerNorm/RMSNorm、SwiGLU：把单 query 执行轨迹、KV cache 估算、旋转例子、归一化结果和门控例子放在通用表达前。
- Token 密度和训练 FLOPs：先用固定文本长度或固定预算做算例，再给通用估算，并明确 tokenizer、长序列、硬件利用率等比较边界。
- 增加“验证集 PPL 从 12 降到 10”的手算追问树，连接指标契约、归因对照、下游评估、安全检查和上线成本；练习新增口头追问树任务。
- 依据 PyTorch 官方文档及论文复核 API 约定、RoPE、6ND 粗估、Chinchilla 和 2026 年 tokenizer 研究；来源与证据边界见 `research/book-12-career-interview-playbook/book12-chapter05-ml-llm-fundamentals-evidence-2026-12-01.md`。

## 验收状态

- Markdown 静态检查：已检查代码围栏配对、本地链接目标和文件末尾换行；检查通过。正文含 41 个数学代码块、49 个 Markdown 链接。
- `git diff --check`：已通过。
- PDF 构建和公式版面检查：`python3 scripts/build_pdfs.py --dry-run` 因环境缺少 `pandoc` 而无法通过；本章修改后的 PDF 尚未生成，公式视觉渲染尚未验收。
- 章节代码：未运行；本次改动为正文教学顺序、示例和引用。
- 后续：继续第六章及本册后续章节，之后推进第十三册及更后册次；不按旧 progress 记录跳过章节。
