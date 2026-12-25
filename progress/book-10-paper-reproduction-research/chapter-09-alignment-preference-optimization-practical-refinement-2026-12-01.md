# 第十册第九章精修记录（2026-12-01）

- 正文：直接精修 `book-10-paper-reproduction-research/chapters/09-alignment与preference-optimization论文线.md`。
- 教学目标：面向初学者，从企业知识助手的排障任务出发，说明对齐训练在项目中的目标、数据、方法选择和评估证据；保留资深工程面试需要的假设、成本、失败诊断和结论边界。
- 主要调整：把原有公式和术语密集的铺陈改为“问题定义—训练信号—SFT—RLHF/DPO—IPO/KTO/ORPO/SimPO 比较—RLAIF—评估—安全与工具—实验复现—面试表达”的顺序；加入长度偏差、误拒/漏拒两个排障案例；删除未运行的 Python 教学 demo，以人工审计和对照实验步骤替代。
- 研究：核对 InstructGPT、DPO、IPO 理论论文、KTO、ORPO、SimPO、Constitutional AI 和偏好评估长度影响研究。事实来源与边界见 `research/book-10-paper-reproduction-research/alignment-preference-optimization-evidence-2026-12-01.md`。
- 章节契约：保留方法脉络、比较条件与结论边界；重点回答不同反馈信号、优化目标和评估协议会怎样影响实验结论。
- 静态检查：15 个主章节标题连续；16 个外部链接，未发现本地链接；无代码围栏；正文末尾空行已清理；`git diff --check` 通过。无代码示例需要运行。

- PDF dry-run：`python3 scripts/build_pdfs.py --dry-run` 未能执行，环境缺少 Pandoc。
