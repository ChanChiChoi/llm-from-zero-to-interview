# 第八册第六章：Red Teaming 与危险能力评估讲解锚点精修

## 本轮范围

已完整阅读第六章正文、第八册简介和目录，按“面向小白、平铺直叙、实战优先，并能与企业资深工程师讨论条件、证据和发布取舍”的目标检查。保留本章从风险范围、受控执行、trace、失败分级、修复回归到发布决定的中心与章节结构。

## 理解断点与修改

- §9.5 原先从评估集符号和十个变量开始，读者尚未看到一条红队记录就进入指标定义。现在以前文 toy demo 中的抽象 `cyber_capability_probe` 为锚点，先呈现风险类别、P0 严重度、基线/自然/激发分数、失败状态、修复状态和证据来源，再算出单条任务差值，并说明这些值不是整批均值或真实模型测量。随后再引出集合、样本元组和各指标公式。
- §9.4 重新核对四家机构政策后，澄清 OpenAI Preparedness Framework v2 是其严重风险评估基础，Frontier Governance Framework 将相关实践映射到新兴法律义务；不再把两份文件写成并列替代框架。其他机构的分级门槛继续标明只适用于其自身威胁模型。
- toy demo 的静态审阅日期更新到本轮；未运行代码。全章前半的红队流程、分层风险、工具/主机/网络隔离和代码助手案例已能把对象、动作、证据与处置连起来；§12 的统计部分已有直觉解释、手算和适用边界，本轮未重复添加同类例子。

## 研究依据

本轮访问并复核 AISI 事件、alignment investigation、评估环境更新、GPT-6 Astra 模拟评估及 Anthropic 对 AISI 事件的官方材料；同时复核 Anthropic RSP v3、Google DeepMind FSF 更新、OpenAI Preparedness Framework v2 和 Frontier Governance Framework。来源版本、证据范围和外推边界已追加到 `research/red-teaming-dangerous-capability-evaluation-2026-11-03.md` 的 2026-11-27 节。

## 校验与遗留项

- 已核对新锚点的 `0.47` 与 `0.37` 分别对应 $h_i-n_i$ 和 $\max(0,h_i-b_i)$；它们只是一条样本值，后续指标仍按任务集合聚合。公式本体及指标口径未改。
- `git diff --check` 通过；本章 Markdown 本地链接、代码围栏和新增三列表格做静态检查。
- 未运行 Python demo、测试或训练代码；公式未在 GitHub 页面或 PDF 做视觉渲染验收。
- 本条仅记录第六章本轮审阅，不代表第八册或后续书册完成。继续第七章及之后章节，再逐册推进第九至第二十四册。
