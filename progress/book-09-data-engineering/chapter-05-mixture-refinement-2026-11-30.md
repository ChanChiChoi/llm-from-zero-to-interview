# 第五章 Data Mixture 与配比：主题思想不变重写

## 本轮范围

- 正文：`book-09-data-engineering/chapters/05-data-mixture与配比.md`
- 章节契约：把能力目标转成采样分布与训练预算；产物是 mixture manifest、消融和能力切片。
- 读者主线：以中英双语通用助手为贯穿案例，解释如何在固定 token 预算下平衡通用文本、代码和数学池。
- 写作路线：依据写作规范 02，将工作流图、贯穿案例、手算、审计表和短代码组合使用；公式放在具体问题之后，用于核算权重、重复暴露和训练目标。

## 主要改动

- 将开篇改为项目交付问题：目标、池版本、权重、计划 token、实际计数、切片评估和下一步决策。
- 把数据标签、池级配比、池内选择和训练顺序分开讲，并补足 manifest、token budget、采样器和能力切片的初次解释。
- 重写配比计算路径：自然比例基线 → 平滑候选 → 计划 token → 平均重复暴露 → 风险门禁和训练后验证；移除将质量、能力标签和风险合并成一个教学效用函数的公式。
- 使用同一案例串联通用/专项池、语言平滑、上采样、去重后重算权重、受控消融和最小计划审计代码。
- 将配比方法改按团队条件选择：低预算单因素对照、proxy 预测、基于反馈调权、多保真搜索和样本级选择；说明成本与外推边界。
- 补充数据阶段采样分母、manifest 与实际采样日志对账、独立验收集和面试解释路径。
- 保留章节原有中心和章级结构；内部小节按更直接的教学路径重新组织。

## 研究证据

本轮核对并用于正文的外部材料见 `research/book-09-data-engineering/data-mixture-practical-evidence-2026-11-30.md`，包括 Megatron Bridge manifest 配置、EACL 2026 方法分类、RegMix、ACL 2025 多语言实验、ATLAS 预印本、混合训练重复暴露预印本、GRAPE 和 NeurIPS 2025 非线性案例。证据没有被用作通用比例建议。

## 静态验收

- `git diff --check -- book-09-data-engineering/chapters/05-data-mixture与配比.md research/book-09-data-engineering/data-mixture-practical-evidence-2026-11-30.md`：通过。
- Markdown 围栏：16 行围栏、成对；6 个 math 块、1 个 Python 示例块。
- 标题空行检查：通过；7 个本地链接均存在。
- 原 Python 代码示例未执行；本轮没有运行测试。
- `python3 scripts/build_pdfs.py --dry-run --book book-09-data-engineering`：未能通过，环境缺少 Pandoc（`Cannot find 'pandoc'`），因此公式和页面排版尚未经过 PDF 渲染检查。

## 后续

第五章已直接改写原章节文件。按书册顺序继续精修第六章；不要依据旧进度记录跳章。全书目标仍是让初学者以实战方式理解，并能基于机制、证据、适用边界与成本和资深项目工程师讨论。
