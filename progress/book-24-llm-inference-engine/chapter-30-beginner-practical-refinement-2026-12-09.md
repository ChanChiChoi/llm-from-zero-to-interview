# 第 30 章 Structured Generation 与 Constrained Decoding：面向小白的实战精修

日期：2026-12-09  
目标文件：`book-24-llm-inference-engine/chapters/30-structured-generation与constrained-decoding.md`

## 本次修改

- 直接重写原章节正文，保留 30.0–30.30 共 31 个二级标题及顺序。
- 用退换货工单信息抽取贯穿章节，按下游接口问题、约束选择、生成期执行、事实/权限校验和性能排障展开。
- 将复杂伪代码改为请求入口表、职责表、排查步骤和面试场景，避免从采样公式或 backend 内部机制开讲。
- 根据当前文档区分 OpenAI `response_format`、native `/generate` `sampling_params`、frontend `select`；说明 choices 是任务模式，不把它当成所有接口共用的 grammar 参数。
- 将 mask 与其他采样参数的顺序、空合法集合的处理、grammar 成本标为 backend/版本相关；强调格式合法不代表事实正确或工具有权限。
- 新增研究证据记录：`research/book-24-llm-inference-engine/book24-structured-generation-evidence-2026-12-09.md`。

## 验收

- 与 `HEAD` 原章节比对，31 个 H2 标题完全一致、顺序一致。
- Markdown 代码围栏成对；无公式分隔符、无行尾空白。
- 章节 6 个 Markdown 链接中，唯一的本地链接指向已存在的研究证据文件。
- `git diff --check -- book-24-llm-inference-engine/chapters/30-structured-generation与constrained-decoding.md` 通过。
- 未运行测试、推理、基准测试或 PDF 构建。

## 资料边界

SGLang 官方文档、当前主分支接口示例和 XGrammar 资料于 2026-12-09 核对。文中没有把某个 backend 的 mask 顺序或论文性能结果推广成通用保证。
