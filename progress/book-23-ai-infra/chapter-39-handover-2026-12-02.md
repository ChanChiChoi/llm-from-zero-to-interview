# 第23册第39章交接：跨类型 Artifact 管理

本轮完成第39章正文重写、大纲契约和研究记录。正文聚焦跨类型 artifact 的身份、manifest、存储层、完整性、血缘、权限、生命周期和删除依赖；没有处理 PDF、运行测试或执行章节代码。

## 交付

- 正文：book-23-ai-infra/chapters/39-artifact管理-dataset-checkpoint-eval-report和deployment-package.md
- 大纲：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/39-artifact管理-dataset-checkpoint-eval-report和deployment-package.md
- 研究：research/book-23-ai-infra/book23-artifact-management-2026-12-02.md

## 编辑判断

- 将逻辑对象、不可变 revision、内容 digest、URI 和可变 alias 分开讲；manifest 同时固定多对象成员、依赖和来源。
- 区分训练恢复 checkpoint 与供评估/部署的模型版本，分别指向第10章和第38章；dataset 质量治理、run 追踪、评估方法、服务回滚分别指向第37、40、41、34章。
- 明确完整性校验、来源真实性和访问授权需要不同证据；使用 OCI descriptor、S3 checksum/ETag、PyTorch DCP 和 OpenLineage 作为有边界的规范或实现例子。
- 删除原稿中统一评分门槛、固定保留时间、合成审计 Python demo，以及把各类产物强行放进一个 deployment package 的假设。

## 核验与边界

- 正文 327 行；正文和章节大纲标题逐项匹配，共24个一级至三级标题。
- 章节研究记录的相对链接存在；代码围栏平衡；新增文件无尾随空格；章节的 git diff --check 通过。
- 正文没有数学公式、代码围栏或 Mermaid。未构建/查看 PDF，未运行测试或代码。
- 资料基于 MLflow、OCI、Amazon S3、PyTorch Distributed Checkpoint 和 OpenLineage 的官方文档；产品字段和后端行为不被当作通用协议，适用限制见研究记录。

## 顺序状态

第39章完成。下一步严格继续第40章。第23册全部63章正文、6份 guide、简介、目录及必要导航同步完成之前，不开始第24册。
