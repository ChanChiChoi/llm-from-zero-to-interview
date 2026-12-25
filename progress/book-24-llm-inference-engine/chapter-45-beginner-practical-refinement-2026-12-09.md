# 第 45 章面向初学者的实战精修记录

日期：2026-12-09

## 修改范围

- 直接重写 `book-24-llm-inference-engine/chapters/45-tiny-llm学习路线.md`。
- 保留大纲 45.0 至 45.25 共 26 个锚点。
- 根据 tiny-llm 官方当前课程修正旧版三周描述为四周：模型到文本、单请求优化、mini-vLLM、coding agent；说明 Week 3 当前带有持续审核标记。
- 按一次生成路径讲解 Attention、RoPE、GQA、RMSNorm/MLP、Generate、Sampling、KV Cache、量化、批处理和分页 KV。
- 纠正旧文的公式先行与过时周次；区分权重量化、KV Cache、FlashAttention、Continuous Batching、Chunked Prefill 和 Paged Attention 的作用。
- 加入固定版本、对照测量、指标边界、改造练习、简历和面试表达。
- 新建研究记录：`research/book-24-llm-inference-engine/book24-tinyllm-learning-route-evidence-2026-12-09.md`。

## 研究与结论边界

- 查阅 tiny-llm 官方 README、课程序言、Week 1/2/3 页面和 Week 4 仓库课程页。
- 课程基于 MLX/Apple Silicon；benchmark、模型规模和具体 kernel 支持范围不外推到其他平台或生产服务。
- 用户要求忽略旧 progress 记录；未使用旧 progress 记录决定本章范围或是否修改。

## 静态检查

- 大纲与正文的 26 个锚点文字完全一致。
- 5 组代码围栏成对，章节内本地研究链接有效。
- 正文无行尾空格；`git diff --check -- book-24-llm-inference-engine/chapters/45-tiny-llm学习路线.md` 通过。

## 后续

继续精修后续章节，按当前有效课程与官方资料核对内容，直接替换正文文件，持续围绕初学者、实战工程和资深面试表达展开。
