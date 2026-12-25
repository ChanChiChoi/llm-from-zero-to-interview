# 第 17 章面向小白与工程面试的精修记录

## 本轮目标

保留按具体版本比较 LLaMA、GPT、Mistral 和 gpt-oss 公开架构的中心内容，把密集参数盘点改成工程师能直接使用的模型身份核验、配置字段解读和上线前验证流程。

## 完成内容

- 用 GPT-3、GPT-4 2023 技术报告和 gpt-oss-20b 说明家族名不能替代具体版本；明确未披露字段应记录为未知。
- 用一条 decoder 信息处理线介绍位置、归一化、头数、可见范围和 FFN/MoE 等比较坐标。
- 通过 MHA、GQA、MQA 解释 Q heads 与 KV heads 的共享关系，并把 KV 成本写成待估算、实测事项。
- 用 Mistral 7B v0.1、Llama 3/3.1 和 gpt-oss 的公开数据区分局部窗口、dense 层、配置上限、论文 context_len 和理论传播范围。
- 增加固定 revision 的 Mistral 配置片段、上线前核对清单和面试回答，面向缓存、长历史回查和 serving 测试。

## 文件

- 正文：`book-21-transformer-architecture-evolution/chapters/17-LLaMA-GPT-Mistral架构对比.md`
- 研究证据：`research/book-21-transformer-architecture-evolution/llama-gpt-mistral-architecture-reading-evidence-2026-12-07.md`
- 本记录：`progress/book-21-transformer-architecture-evolution/chapter-17-beginner-practical-refinement-2026-12-07.md`

## 验收状态

- 正文章节组织和主体：已完成，保持 17.1–17.6。
- 静态检查通过：17.1–17.6 共 6 节；18 个 Markdown 链接，其中 10 个本地链接全部存在；4 条代码围栏闭合；正文与研究/进度记录无尾随空格；`git diff --check` 通过。
- 自动化测试与 PDF 构建：未执行。

## 后续

继续审阅第 18 章及后续章节，不依照旧 progress 记录决定跳过。
