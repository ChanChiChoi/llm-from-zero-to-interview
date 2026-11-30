# 第九十一章精修审计：Qwen3-Omni Thinker-Talker、AuT 与流式多模态（2026-11-26）

## 修改决定与旧稿诊断

本章按主题思想不变重写，依照有效的[第九十一章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/91-Qwen3-Omni-Thinker-Talker-AuT与流式多模态.md)把对象固定为 Qwen Team 2025 年技术报告 v1。旧稿把模型结构与服务状态、首包延迟、异步调度、训练配方和榜单信息并置；部分位置还容易把时间表示粒度写成延迟、把 MTP 名称理解为一次性并行，或把 Thinker/Talker 文本接口写成确定的数据流。这样读者不易判断结论属于模型报告、宿主处理还是 serving 实现。

重写围绕一条可追踪路径展开：音频/视觉编码与文本 token → TM-RoPE 位置组织 → Thinker 理解和文本生成 → Talker 逐帧 codec 输出 → MTP 残差预测 → Code2Wav 波形解码。服务 runtime 和宿主模块只用于说明章节边界；本章不作未有证据支持的线上性能判断。

## 研究依据与证据边界

本轮建立[Qwen3-Omni 架构来源记录](../../research/model-update-2026-09/qwen3-omni-source-notes.md)，以 Qwen Team 技术报告 v1、固定 revision 官方 README 和 LREC 2026 多模态教学讲义为主要材料。报告支持 AuT encoder、视觉 encoder、TM-RoPE 位置约定、两个 MoE 主模块、Talker 多码本路径、MTP 与 Code2Wav 的组件级说明；参数值保留报告中的近似口径，未从参数表推导未披露的专家路由、层维度或吞吐。

报告对 Talker 文本路径的 2.1、2.4、2.5 节及 Figure 2 有不同粒度的表述。本章区分高层文本表示、离散文本 token、当前流式文本和多模态特征，保留 tensor-level 接口未知。TM-RoPE 的视频位置按报告描述的帧 timestamp 调整，但没有补造通用毫秒取整规则；AuT 的 12.5 Hz/约 80 ms 是表示粒度，不作为首包延迟。MTP 按报告写成 fixed-step 自回归 dense Transformer，不宣称全部残差码本一次并行。2026 年 Qwen3.8-Omni-Flash 作为另一模型报告单独标记，不倒灌到 Qwen3-Omni v1。

## 正文与配套同步

正文、完整大纲、读者目录和设计目录的 6 个 H2、19 个 H3 标题名称、层级和顺序一致。两份目录指向当前正文；正文和大纲交代各自与第十五册、第九十二章、第九十三章、第二十四册及 Agent/harness 内容的分工。`BOOK_SERIES.md`、`ROADMAP.md`、`PAPERS.md`、`KNOWLEDGE_GRAPH.md`、`GLOSSARY_EN_ZH.md`、`INTERVIEW_BANK.md`、`EXERCISES.md`、`PROJECTS.md` 与第二十一册架构时间线已按模型架构和证据边界同步。

## 静态复核与未完成项

章节正文含行内 MathJax 表达式；源码扫描得到 64 个美元定界符（32 对），无块级 `math` 围栏。已检查参数口径、频率与时间粒度、带单位值及上下文对应关系；正文没有代码或 Mermaid 围栏。正文、大纲、研究记录及第 91 章目录入口的本地链接经静态解析后均指向存在的文件；正文中指向 Book20 的入口已改为实际存在的 `目录.md`。共享索引中的其他历史缺失链接不计入本章链接结果。

`git diff --check` 通过；正文、大纲、来源记录、两份目录的第 91 章入口、时间线与 PAPERS 专题块共 20 个本地 Markdown 链接目标静态检查无缺失。GitHub 页面上的逐式 MathJax 实际渲染尚未确认，因此公式门禁未全部通过；本轮未发布这批本地修改，也未更新 PDF。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建。目标读者试读、外链终审及第二十一册连续复读仍待后续门禁。

第二十一册第 1—91 章已完成首轮正文审阅与修订，第 92—95 章待精修；下一入口为第九十二章《Qwen3-VL：Interleaved-MRoPE、DeepStack 与视频时间戳》。全套书精修 goal 继续 active。
