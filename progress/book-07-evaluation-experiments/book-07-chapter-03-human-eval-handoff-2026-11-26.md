# 第七册第三章精修交接记录

记录日期：2026-11-26

## 本次工作范围

遵循本轮精修的核心目标：面向小白、平铺直叙、偏实战，让读者能向资深项目工程师说明人工评估测什么、怎么保证流程可信、失败如何定位及发布如何取舍。编辑原章节，不建立独立精修稿目录。

## 已完成

- 原位改写 book-07-evaluation-experiments/chapters/03-human-eval与pairwise-eval.md。
- 保留原有 18 个主节及全部子节标题和顺序。
- 用客服知识库场景讲解 rubric、绝对评分、成对比较、tie、用户偏好与专业有效性、标注一致性、位置与长度偏差、样本量和成本、LLM judge 校准及发布判断。
- 精简 Elo/Bradley--Terry 和研究案例的篇幅，研究结果只作为明确标注边界的设计证据。
- 将诊断 demo 缩短到核心分析信号；代码仅静态审阅，未运行。
- 新增来源事实和边界记录：research/book-07-evaluation-experiments/book07-human-eval-evidence-2026-11-26.md。

## 静态检查

- git diff --check -- book-07-evaluation-experiments/chapters/03-human-eval与pairwise-eval.md 通过。
- Markdown 围栏标记共 52 个，数量成对。
- 已检查本章本地 Markdown 链接目标。
- 未运行测试；示例代码未执行。

## 继续范围

下一目标是第七册第四章，之后按本轮明确的全书目标继续向第 24 册推进；不以旧进度记录决定跳章或提前停止。
