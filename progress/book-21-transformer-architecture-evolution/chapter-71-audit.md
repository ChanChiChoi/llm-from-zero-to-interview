# 第二十一册第七十一章精修审计

## 任务与旧稿诊断

本章按“主题思想不变重写”执行。旧稿 356 行、36 个二级标题，把递归状态的定义、代数、状态缓存、speculative decode、事务、snapshot/restore、迁移、tenant、容量规划、监控、endpoint 和生产排障流程反复混写。它既没有沿一个具体状态更新机制讲清“前缀怎样进入状态、状态怎样产生输出”，又把模型数学状态与 serving 实现策略混为一谈；若干状态求和、回滚和服务 API 主张不能推广到不同递归架构。

修订保留“递归模型怎样以状态延续历史”这一中心问题，删除泛化的运维流程。正文聚焦状态转移与读出、具体递归轨迹、整段并行/分块执行、固定状态的存储与任务代价、序列边界，以及数学状态与运行时缓存表示的区别。

## 结构与范围决定

本章现行结构为 6 个二级标题、16 个三级标题。主线从显式 KV 的逐位置地址转到递归表示，再解释 RetNet 矩阵状态的累积、衰减与 query 读出；用 Mamba2 v2.2.4 的 conv_state/ssm_state 说明一个模块可以有多个状态对象。随后区分递归关系、并行扫描和 chunkwise recurrent，比较状态大小相对上下文长度的增长方式及访问路径，说明 reset 与分块连续性，最后明确模型状态机制和 serving 生命周期的边界。

第 69 章负责混合模型中各层采用的历史表示；第 70 章负责逐 token latent cache 与保真。第 71 章负责递归状态的模型语义与状态延续，不再讲通用状态池、调度、tenant、snapshot、迁移、抢占或生产 API；这些运行时细节按具体系统交给第二十四册。

完整现行结构见[第七十一章章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/71-Recursive-State-Cache递归状态缓存.md)。

## 研究依据与边界

研究问题、来源版本、阅读位置和证据边界见[递归状态缓存研究记录](../../research/book-21-transformer-architecture-evolution/recursive-state-cache-boundaries-evidence-2026-11-24.md)。

- RetNet 原论文用于核验矩阵递归、query 读出、parallel/recurrent/chunkwise 三种计算表示；论文效率结果不外推。
- Mamba 原论文用于核验输入选择性状态更新、selective scan 和序列边界语义；具体实现与性能按论文版本及环境限制。
- Mamba 官方仓库 tag v2.2.4 用于说明该 Mamba2 实现的 step 同时接收 conv_state 与 ssm_state；不将固定版本接口推广为架构通则。
- ReplaySSM arXiv v1（2026-10-09）及作者团队说明用于展示 checkpoint 加近期输入缓冲的实现选择；仅作新预印本机制例证，不引用其性能数字。
- Waterloo STAT 946 W25 notes 仅用于检查 RetNet 机制的教学组织；技术定义以原论文核验。

## 正文、配套与验收

- 重写正文并新增完整章节大纲；同步第二十一册读者目录和设计目录的标题层级及大纲链接。
- 新增练习 31CD、面试题 31CE、PAPERS.md 第 68 项及知识图谱中的递归状态/执行形态/边界链；术语表补充 Recursive State / Recurrent State。
- 正文、大纲和两份目录共 22 个编号标题（6 个 H2、16 个 H3）名称、层级及顺序一致。
- 正文 9 个 Markdown 链接均有效；练习、面试题和 PAPERS 编号各唯一。
- 数学源码含 4 个顶格 math 围栏，围栏成对；行内美元定界符成对、无单行未配对。RetNet 三步状态展开、query 读出及状态 payload 账本已核对；课程教学设定明确标注。
- git diff --check 通过。公式源码与数学含义已静态检查，但 GitHub MathJax 页面未实际查看，公式视觉渲染门禁仍待验；目标读者试读、外链终审及第二十一册连续复读亦留待全册门禁。
- 未运行测试、模型、API、benchmark、代码或 PDF 构建；未更新 PDF 或 plan.md。

第二十一册第 1—71 章已完成首轮正文修订，第 72—95 章共 24 章待精修。下一入口为第七十二章《p-RoPE：局部与全局位置处理》。全套书精修 goal 继续 active。
