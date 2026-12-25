# 第十四章《策略自适应多模态安全分类器》小白实战精修（2026-11-30）

## 本轮目标

从零基础读者的项目路径检查分类信号、策略决策和工具执行的讲解，重点看读者能否把模型卡信息转成部署、评估和面试讨论中的工程判断。章节正文与当前写作规范 02 的教学锚点为依据，不用旧 progress 记录决定取舍。

## 评估与修改

- 本章已有“截图任务 → 分类器输入和分数 → 权限与策略 → executor → 审计与回滚”的主线；分类公式、阈值、校准、成本和事故链均先给具体数字例子，主体讲解适合保留。
- 将策略适应性评估开头补成同一张报销截图在两种企业政策下产生不同正确动作的例子，帮助读者理解为什么要做同图像、跨政策的 holdout。
- 修正 Shieldstral 的产品运行边界：Mistral 官方目录标记 Public Preview，但官方 Cookbook 明确当前仅支持自托管、没有 Mistral API endpoint。正文不再把目录状态误写成托管服务，也不把通用 Serverless API 生命周期规则套成 Shieldstral endpoint 承诺。
- 删除 14.13.2 中重复的一段 chunk 聚合限制说明。
- 在来源列表中补入官方 Shieldstral Cookbook，便于读者核对自托管调用方式。

## 研究核验

- 重新检查 Shieldstral 官方模型目录、模型卡、官方 Cookbook、Serverless API 生命周期文档和技术报告 v2；核对 Public Preview 状态、无 Mistral API endpoint、3B/3.8B 规格口径、32k 训练序列及作者报告数字。
- 重新检查 PolicyShiftBench 的图像/政策规模、同图像标签翻转和 PSS 定义，以及 SingGuard v3 中动态规则结果和局限。数据仍按各自论文协议解释，不横向当成 Shieldstral 实测。
- 当前产品边界和来源版本记录在 `research/跨册专题/评测与安全/policy-adaptive-multimodal-safety-classification-2026-11-03.md`。

## 验收范围

- 修改限于教学锚点、产品事实边界、重复内容和来源导航；没有改代码示例、公式语义或章节组织。
- 执行 `git diff --check` 与 Markdown 代码围栏奇偶检查；没有运行代码示例、测试套件或 PDF 构建。
