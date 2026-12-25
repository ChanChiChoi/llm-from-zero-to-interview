# 第 23 册第 5 章交接：GPU 利用率、MFU、HFU 与训练效率指标

- 日期：2026-12-01
- 状态：正文、章节大纲契约与研究记录已完成。
- 修改文件：
  - 正文：`book-23-ai-infra/chapters/05-gpu利用率-mfu-hfu与训练效率指标.md`
  - 章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/05-gpu利用率-mfu-hfu与训练效率指标.md`
  - 研究记录：`research/book-23-ai-infra/book23-training-efficiency-2026-12-01.md`
- 修订重点：区分 GPU utilization、SM/Tensor/DRAM 活动、显存占用、MFU 与 HFU；统一 token、时间窗口和峰值算力口径；把重叠阶段和通信关键路径纳入解释；区分 strong/weak scaling 与整段作业 wall-clock goodput；移除无来源阈值和虚构审计分数。
- 验收：复读修订稿；确认公式围栏和 Mermaid 围栏闭合、章节结构完整、行尾无空白；`git diff --check` 通过。未运行测试或构建，未读取仓库 PDF。
- 研究来源与边界：见 `research/book-23-ai-infra/book23-training-efficiency-2026-12-01.md`。
- 下一步：继续第 23 册第 7 章“GPU 集群架构——单机多卡、多机多卡和机柜级互联”，完成全册后再开始第 24 册。
