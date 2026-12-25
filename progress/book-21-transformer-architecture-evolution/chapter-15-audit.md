# 第十五章《Transformer 在流式、在线和低延迟场景的局限》精修审计

审阅日期：2026-11-20。状态：章节职责与边界复核、章级研究、结构调整、主题重写、练习/题库同步及静态验收完成。正文不含公式或代码；未运行测试、模型、API、benchmark 或 PDF，也未更新 `plan.md`。

## 读者契约与跨章边界

- **前置：** 读者已了解 causal attention、自回归生成和基本 KV Cache。第十五章只唤回理解延迟所需的 prefill/decode 与历史状态，不重讲 attention 复杂度、KV 容量、窗口 kernel 或 serving 调度实现。
- **离章结果：** 能区分输入分段到达、模型逐 token 输出和在线 serving；解释自回归输出的依赖、prefill 与 decode 对等待的不同影响、KV 复用并不消除历史读取与增长状态；能判断一个流式问题来自输入策略、模型结构还是 runtime 排队；能说明固定递归状态如何改变历史访问及其证据边界。
- **本章职责：** 接续第十四章的显式历史与递归状态概念，说明这些表示对流式输入、首 token 和后续 token 延迟的含义，为第十六章 decoder-only 架构讨论提供在线推理语境。
- **范围外：** 第十一章主讲 KV 容量和逐层 cache；第十九章主讲窗口/稀疏 attention；第二十章主讲 attention kernel 和 PagedAttention；第二十四章主讲线性 attention；第二十九至三十三章主讲 SSM/RNN/Mamba 机制和硬件；第四十二/四十三章主讲替代及混合架构比较。第六册第二、五、六章主讲推理基础、引擎、批处理和调度；第十三章主讲生产系统设计。

## 研究发现与去向

来源、查阅位置、版本、搜索范围和证据边界见[流式、在线与低延迟研究记录](../../research/book-21-transformer-architecture-evolution/transformer-streaming-online-latency-2026-11-20.md)。本轮主题扫描确认以下主线：

| 主题 | 证据支持范围 | 正文处理 |
| --- | --- | --- |
| 流式输出不等于流式输入 | Vaswani 等说明逐步自回归 decoder；Ma 等在同步语音翻译任务中研究增量输入、部分输入下生成、连续输入和 latency/quality 评价 | 15.1 分开三种“流”，用具体论文说明特定在线输入模型需要读写策略；不推广为所有流式任务方案 |
| TTFT、TPOT/ITL 与端到端等待 | NVIDIA benchmark 指南定义自身工具指标并指出计时边界差异；Chip Huyen 的教学章节将 prefill 与 TTFT、decode 与 TPOT 对齐 | 15.2 用时间线和表格说明指标用途及口径限制；不报告无 workload 的延迟数字 |
| 自回归依赖与显式上下文状态 | Vaswani 原论文定义 decoder 逐步消费之前输出；Mamba 原论文讨论 attention 显式保存上下文与有限递归状态的对照；第十一章负责 cache 容量主讲 | 15.3 解释普通逐步 decode 的因果依赖、K/V 复用和仍需访问历史的边界；容量细节回链第十一章 |
| 流式输入的模型结构要求 | Ma 等的 augmented-memory encoder/wait-k 是特定翻译模型及任务实例 | 15.4 说明完整双向上下文、分块输入、位置/mask/state 一致性及等待/质量取舍；不写成 speech serving 教程 |
| Runtime 调度可以调节而不能消除架构依赖 | Orca OSDI 2022、Sarathi-Serve 2024、vLLM v0.25.1 V1 文档分别支持逐迭代调度、chunked prefill 和版本化 token budget 取舍 | 15.5 用作模型约束与 serving 干扰的分层例子；调度与压测实操回链第六册 |
| 递归状态作为替代表示 | Mamba 原论文描述输入相关 selective state、parallel scan 和论文实验设置 | 15.6 只解释有限状态压缩历史并改变随机回看能力；不把线性复杂度或论文吞吐外推为无条件低延迟 |

## 结构与正文修改

- 旧稿有 23 个小节；其中时间预算、取消语义、状态机、安全副作用、公平性、benchmark 和上线 gate 多次重复，且扩展为 serving runtime 手册。按模块 02a 先确定本章主结果及跨册职责，再将结构重组为六节：流式类型、等待指标、自回归与 KV、增量输入、调度层缓解、有限状态取舍。章名、文件路径和在目录中的位置保持不变。
- 旧稿中的纯 Python 延迟演示使用未绑定硬件或 workload 的自设系数；删除，避免读者把教学数字当成延迟预测。删除无法从模型自身推出的固定 token budget、状态机、admission 公式、租户隔离/工具事务验收和自拟上线评分门；生产系统内容由第六册与相关系统章节承接。
- 主题正文重新写作，建立“输入何时可用—prefill 何时结束—首 token 何时可见—后续 token 如何依赖—历史状态怎样保留—调度器能改变什么”的解释路径。保留一个指标比较表和一个在线输入/输出分类表；没有公式或可执行代码，因为本章读者结果不要求公式推导或程序复现。
- 关键边界明确：流式输出并非 Transformer 不可用；自回归依赖属于普通逐步解码机制；prefill 与 decode 的实时瓶颈依 workload/runtime/hardware；chunked prefill 是调度层缓解，不是消除 token 依赖；递归状态的速度与质量结论必须绑定来源设置。
- 新增 `EXERCISES.md` 31T，将输入流、输出流、并发排队和递归状态放进同一条可手绘时间线；在 `INTERVIEW_BANK.md` 增加第 52 题，覆盖“Transformer 能否流式/在线”的常见混淆。TTFT、TPOT、ITL 与 serving 调度术语已有 glossary/题库定义，不重复增加条目；`PAPERS.md` 已有 Orca、Sarathi 和 Mamba 入口，本章正文直接链接 Ma 等同步翻译论文。

## 静态验收与遗留项

- H2 为 `15.1—15.6` 连续；正文有 2 张职责不同的表，无代码、Mermaid 或 math 围栏，无美元定界符；不触发本章公式渲染专项门禁。
- 外部原始论文/官方页面及教学来源按主张放置链接；vLLM 仅称 v0.25.1 文档，不将其当前策略外推到其他版本。
- 本地链接共 11 个实例、10 个不同目标，均指向现存章节：第 11、19、24、29、32、42、43 章及第六册第 2、5、6 章。目录只索引章节文件名，文件名及章名未变，无需改动目录或简介。
- `EXERCISES.md` 31T 和 `INTERVIEW_BANK.md` 52 均指向本章；术语表及知识图谱保留已有 serving 节点，本轮不复制重复概念。
- `git diff --check`、本地目标存在性、H2 连号和 Markdown 结构检查通过。未执行全项目外链巡检；目标读者试读、第二十一册连续复读及第十二/十四章历史公式的 GitHub MathJax 渲染仍留待后续整册门禁。PDF 按用户要求不更新。
- 下一入口：第十六章《Decoder-only 为什么成为通用 LLM 主流》。全套书精修 goal 继续 active。
