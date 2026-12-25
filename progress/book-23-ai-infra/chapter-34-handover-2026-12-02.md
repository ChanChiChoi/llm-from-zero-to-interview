# 第 23 册第 34 章交接（2026-12-02）

## 状态

- 第 34 章已按本次新建的章节契约完成；正文标题与契约逐项一致。
- 第 23 册有 63 个编号章节和 6 篇 guide。当前完成到第 34 章；下一章为第 35 章“推理平台系统设计面试题”。第 23 册完整完成前不开始第 24 册。
- 未读取既有 progress 记录；本文件为本次新增交接。

## 本章修改

- 删除固定流量阶梯、未经上下文校准的统计/审核门槛和合成 Python 发布审计器。
- 重组发布对象、版本身份、离线契约校验、滚动更新/canary/A/B 的差异、稳定 assignment、实验污染与 SRM、样本质量、停止规则、端到端回滚和请求级审计证据。
- 新建章节契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/34-灰度发布-ab测试-回滚和模型版本管理.md`。
- 研究记录：`research/book-23-ai-infra/book23-model-release-experiments-2026-12-02.md`。
- 静态检查通过：契约标题匹配；正文 289 行、17 个外部链接；数学分隔符、代码标记成对；无尾随空格；目标文件的 `git diff --check` 无问题。

## 研究与边界

- 主要来源：Kubernetes Deployment、Argo Rollouts Canary、MLflow Model Registry、Google SRE Canarying Releases、Microsoft Research 在线实验工程资料、Johari 等人的 always-valid inference 论文。
- 数学表达式源码已检查；目标平台的公式视觉渲染未验证。未构建或检查 PDF，未运行代码或测试。

## 下一步

按第 35 章继续，先检查现有全文和章节契约；核对推理平台系统设计题的范围、案例和最新证据，再依序处理第 36–63 章及 6 篇 guide。最后检查第 23 册的简介、目录和链接；完成后才开始第 24 册。
