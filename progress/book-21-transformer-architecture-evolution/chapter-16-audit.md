# 第十六章《Decoder-only 为什么成为通用 LLM 主流》精修审计

审阅日期：2026-11-20。状态：职责与结构复核、章级研究、主题重写、练习/题库同步及单章静态验收完成。依据本册架构审计与第十五章交接推进；全书精修 goal 保持 active，不更新 PDF 或 `plan.md`。

## 读者契约与章节职责

- **前置：** 已理解 Transformer block、attention 可见范围、自回归 next-token prediction，以及预训练和生成的基本流程。
- **离章结果：** 能把架构、预训练目标和任务格式分开；能解释 encoder-only、encoder-decoder 与 decoder-only 的信息流；能说明 decoder-only 如何把多种文本任务统一成“给定前缀，预测后续 token”；能依据受控研究解释其通用生成优势和其他架构保留的适用空间。
- **承接与交接：** 本章给出第 16—23 章现代 LLM 架构段的入口；第 17 章继续讲现代 GPT/LLaMA/Mistral block 及配置，第 51 章主讲 GPT 谱系、scaling 和 ICL。第 8、9、12、15 章分别主讲 mask/监督、并行与 scaling、ICL 证据、流式与延迟；第六册/第二十四册承接系统与 serving 实作。

## 旧稿问题诊断

旧稿 25 个 H2、约 893 词，围绕“decoder-only 为什么通用”重复展开多个版本的主旨和总结。它把架构家族与典型目标直接绑定（例如将 encoder-decoder 直接定义为条件生成/去噪），未充分区分架构、objective 与 task interface；多个例子和公式与第一、八、九、十二章重复。章节后半扩展到 chat template 版本化、工具协议、数据 packing 泄漏审计、长上下文预算、serving gate、架构评分公式和多系统算例，越过本章的架构解释职责；混入用于读者结果非必需的 Python 示例与代码状态断言。

重写方向：保留“统一序列接口解释通用生成”的问题意识，先定义三类信息流，再区分训练目标和任务格式，随后解释生成/提示接口与规模化实践的契合，最后用对照研究约束“decoder-only 普遍最优”的说法。以受控比较而非模型家族名给出判断边界。

## 研究与结构决定

本章已确认的[结构大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/16-Decoder-only与通用LLM.md)及[研究记录](../../research/book-21-transformer-architecture-evolution/decoder-only-general-llm-2026-11-20.md)列出职责、外部主题和证据边界。综合 T5、Wang 等、UL2、GPT-3 和 2025 年 encoder-decoder/decoder-only 比较研究，结构与目标须分轴讲；decoder-only 主流可解释为生成任务接口与训练/使用路径匹配、并在规模化模型上展示广泛任务能力，但这些来源没有完全因果隔离架构、数据、计算和微调贡献。T5 和后续比较提供不同任务/训练设置下的 encoder-decoder 反例。

按章节契约将原稿重组为六节：

1. 架构、预训练目标和任务格式的边界；
2. 同一任务中的三类 Transformer 信息流；
3. next-token 目标如何承载多种文本任务；
4. 统一生成接口、规模化使用与 few-shot 证据；
5. 其他架构的优势与比较证据边界；
6. 信息流视角的结论和架构判断顺序。

不保留无读者结果需要的代码和 runtime/system 教程。正文可用统一序列示例和比较表；如无需数学推导，不新增公式。第十七章与第五十一章现有内容重叠较多，故本章不扩展 GPT 系列细节、ICL 机制或 modern block 组件；其后续精修按各自职责再处理。

## 正文修改与同步结果

- 重写后正文沿“拆设计维度—追踪信息流—看训练与使用接口—对照证据—判断适用范围”推进。明确 decoder-only 不是无输入处理的系统；prefix LM 的前缀可见范围不改变其目标序列；decoder-only 也不保证每个 token 在每种训练配方中都计入 loss。
- T5 的 text-to-text 比较、Wang 等对 architecture/objective/finetuning 的比较、UL2 设计及 2025 年 RedLLM/DecLLM 预印本各自绑定原论文配置。GPT-3 只用作特定模型在论文任务上的 few-shot 例子；没有把趋势解释写成经因果隔离的结论。
- 同步 `EXERCISES.md` 31U 与 `INTERVIEW_BANK.md` Transformer Q6。术语表、论文索引和知识图谱已有相关概念入口，未重复增加。

## 静态验收与遗留项

- H2 `16.1—16.6` 连续；3 张表各自承担概念维度、信息流和任务序列化说明。正文没有公式、代码围栏或 Mermaid，因此不触发代码运行或公式渲染门禁。
- 本章 6 个本地章节链接分别指向第 8、11、12、15、17、51 章，目标均存在；对本章、结构大纲、审计、研究记录及练习/题库做本地链接与尾随空白检查，未发现缺失或空白问题；`git diff --check` 通过。
- 研究记录中论文和讲义页面已按相关部分阅读；未对仓库中所有既有外链做逐条可达性巡检。目标读者试读、第二十一册连续复读、第十二章两处和第十四章一处历史块公式的 GitHub MathJax 实际渲染仍待全书门禁；PDF 按要求不更新。
- 下一入口：第二十一册第十七章《LLaMA、GPT、Mistral 风格架构对比》。全套书精修 goal 继续 active。
