# 第25册代码目录重命名（2026-12-23）

## 用户要求与决定

- 用户指出后续第26、27册也需要独立的代码目录，若继续使用顶层 projects/ 会产生命名冲突。
- 将顶层 projects/ 重命名为 projects-25-vertical-post-training/，与书册目录 book-25-vertical-post-training/ 对应；其中保留 customer-support-workflow/（第25册当前主线项目）和 bank-support-ticket-routing/（旧方案历史项目）。

## 同步范围

- 全仓扫描并替换文本引用：projects/customer-support-workflow -> projects-25-vertical-post-training/customer-support-workflow，projects/bank-support-ticket-routing -> projects-25-vertical-post-training/bank-support-ticket-routing。
- 已更新路径引用的文件包括：第25册正文（含章纲目录）、progress/ 与 research/ 记录、PROJECTS.md、第25册相关章纲结构文件，以及 projects-25-vertical-post-training/ 内 README/合同/脚本中的旧路径。
- README.md 目录树同步改为 projects-25-vertical-post-training/。
- book-llm-engineer/chapter-78 中的 projects/ 和外部 URL 中 docs.vllm.ai/projects/... 等不是本仓库代码目录引用，保持不变。
- 未移动 .venv 内依赖文件内容；旧 .venv 随目录整体移动，不作为版本控制内容。
