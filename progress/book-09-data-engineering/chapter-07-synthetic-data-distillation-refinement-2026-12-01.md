# 第九册第七章精修记录

日期：2026-12-01

## 范围与目标

- 正文：book-09-data-engineering/chapters/07-synthetic-data与distillation-data.md
- 依据第九册目录的章节问题与交付物：说明怎样生成和筛选合成数据、记录 generator/teacher 血缘、验证样本并制定合成占比策略。
- 讲解目标：以初学者熟悉的订单查询客服助手为贯穿样例，让读者能说明任务定义、teacher/student 信号、可执行验证、评测污染、训练预算和失败边界。章节先走具体样本流程，再补概念和比例公式。

## 修改内容

- 在原章节文件内直接整体改写，没有新建精修稿目录。
- 用“student 把运输中误判为已送达”的能力缺口展开样本契约、模拟环境、teacher 示范、验证器、去重、训练和留出集评估。
- 将合成数据与蒸馏监督拆成两个维度，说明响应级模仿与经典软目标蒸馏的接口区别。
- 保留一个晚于样本示例出现的合成/蒸馏 token 占比公式，并明确交集只计一次、统计口径需固定。
- 将原有冗长脚本演示改为样本审计表和逐层验证方案；移除依赖任意评分权重/阈值来代替正确性判断的示范。
- 保留 Self-Instruct、WizardLM、phi-1 等方法案例，但把结果绑定到论文设置；增加工具数据验证、企业 agent 合成闭环、蒸馏软目标和递归生成风险的研究依据。
- 在章节开头引用第三、第五、第六章，结尾交接到下一章偏好与安全数据。

## 研究证据

- 新增：合成数据基础方法与质量验证证据（research/book-09-data-engineering/synthetic-data-foundations-and-validation-2026-12-01.md）
- 复用既有专题证据（research/book-09-data-engineering/synthetic-data-distillation-practical-evidence-2026.md）
- 新事实以主论文页面、ACL Anthology、Google Research 论文页及 ServiceNow/Hugging Face 技术文章核对；没有复现实验或运行论文代码。

## 静态验收

- 章节 409 行；Mermaid 围栏和显示公式围栏均成对。
- 相对 Markdown 链接目标检查通过，没有发现断链。
- git diff --check 通过。
- python3 scripts/build_pdfs.py --dry-run --book book-09-data-engineering 未能完成：环境找不到 Pandoc。因此公式源代码成对，但 PDF/目标阅读器的公式视觉验收仍未完成。
- 没有运行自动化测试或示例代码。
