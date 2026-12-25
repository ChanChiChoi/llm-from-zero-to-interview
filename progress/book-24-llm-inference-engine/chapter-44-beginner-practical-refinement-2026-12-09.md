# 第 44 章面向初学者的实战精修记录

日期：2026-12-09

## 修改范围

- 直接重写 `book-24-llm-inference-engine/chapters/44-nano-vllm学习路线.md`。
- 保留大纲 44.0 至 44.23 共 24 个锚点。
- 将阅读路线改为沿一次 `generate()` 请求追踪，按 Sequence、Scheduler、Block Manager、Model Runner、Attention、Sampler 逐层解释。
- 加入请求对象接力表、KV block 生命周期问题、调度决策与指标取舍、可复现练习和简历/面试表达。
- 增加对项目版本的提醒：GitHub 当前未发布正式 release，建议固定 commit；不将 README benchmark 外推成生产能力或自有测量结果。
- 新建研究记录：`research/book-24-llm-inference-engine/book24-nanovllm-learning-route-evidence-2026-12-09.md`。

## 研究与结论边界

- 查阅 nano-vLLM 官方 README、仓库目录、示例和 engine 源码文件。
- 项目路径和功能以学习者固定的 commit 为准；具体接口、优化和支持范围可能随仓库更新。
- 用户要求忽略旧 progress 记录；未使用旧 progress 记录决定本章范围或是否修改。

## 静态检查

- 大纲与正文的 24 个锚点文字完全一致。
- 8 组代码围栏成对，章节内本地研究链接有效。
- 正文无行尾空格；`git diff --check -- book-24-llm-inference-engine/chapters/44-nano-vllm学习路线.md` 通过。

## 后续

继续精修后续章节，直接替换正文文件，保持零基础读者能跟上、工程上可操作、面试中能用证据讲清取舍。
