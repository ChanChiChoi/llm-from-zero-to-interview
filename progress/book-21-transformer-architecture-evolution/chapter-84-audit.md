# 第八十四章精修审计

日期：2026-11-25

## 旧稿诊断与结构决定

旧稿把 GLM-5.3-Flash 的模型结构与排行榜配置、API/tool streaming、MTP serving、EPD、SGLang/vLLM 多版本源码差异和一个多机制 Python demo 接在同一条主线上。读者很难分辨哪些是 checkpoint 架构、哪些是官方产品能力、哪些只是某个 runtime 的发布版本行为；其中 serving/manual 与本册“解释架构造成的计算、内存和通信约束”职责不符。旧稿也将 `index_topk=2048` 说成不能确认为候选预算、对视觉 encoder 缺少明确证据边界，且 mHC Sinkhorn 伪代码按先行后列归一化，和第 78 章按原论文核验的先列后行次序相反。正文所指 `glm-5.3-flash-source-notes.md` 在研究目录中不存在。

按主题思想不变重写，保留“GLM-5.3-Flash 混合注意力、mHC 与视觉闭环”中心，但先新建有效章节大纲。新正文聚焦固定 checkpoint 的 45 层结构、KDA 状态与稀疏 MLA/DSA 的互补、IndexPool 候选压缩、mHC 字段和约束边界、视觉反馈的模型/宿主分工，以及发布方效率主张的适用范围。删除 API 协议、排行榜快照拼接、逐版 serving recipe、EPD 配置与大型教学代码；有关信息保留在其他书册和研究索引适用的位置，不再由第 84 章承担。

## 研究入口与大纲

本轮核验 Z.ai GLM-5.3-Flash 模型卡、产品文档与官方博客，读取固定 config revision `b98f72538870b0dbf6b796581c19b99527eb6089`、Hugging Face Transformers 的 GLM5-Next 文档、SGLang 相关架构说明，以及 mHC 原论文和 Sebastian Raschka 的模型架构笔记。来源支持范围、版本差异和未验证边界写入[GLM-5.3-Flash 架构证据记录](../../research/model-update-2026-09/glm-5.3-flash-source-notes.md)。

新建[第八十四章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/84-GLM-5.3-Flash混合注意力与视觉闭环.md)，以固定 config 复原每三层 KDA 后接一个稀疏 MLA/DSA、末尾追加 KDA 的 45 层层表；另列 dense/MoE FFN 布局。IndexPool 明确区分压缩索引器 key 与主 KV 表示；视觉闭环限定为外部执行器与独立验证协作，不推断未公开的视觉训练 recipe。

## 正文精修与同步结果

正文按新大纲主题思想不变重写，聚焦固定 checkpoint 的 45 层结构、KDA 与稀疏 MLA/DSA 的互补、IndexPool、mHC、视觉 coding loop、资源账本和发布方比较边界。标准 GLM-5.3 与 Flash 的模型身份分开；候选检索失败、有限轮 Sinkhorn、视觉执行/验收以及 3.01×/4.44× 主张均按证据范围表述。API 协议、runtime 多版本配方、MTP/EPD 教程与大段示例代码从第 84 章主线移除。

正文、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/84-GLM-5.3-Flash混合注意力与视觉闭环.md)、读者目录和设计目录的 10 个 H2、26 个 H3（共 36 个编号标题）名称、层级和顺序一致。更新了 `PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md` 与 `KNOWLEDGE_GRAPH.md`；Serving/runtime 来源与题目保留在单独的跨册参考范围，未继续归到第 84 章。全局术语表不改，因其服务多册且术语本身仍有效。

静态检查结果：四份文件中的章节标题逐项一致；正文 4 个代码围栏标记成对，均为概念文字图，没有可执行代码或 MathJax 公式；章节、大纲和两份目录中的本地 Markdown 链接均可解析；`git diff --check` 通过。未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建，也未检查 GitHub 页面渲染。第 84 章没有公式渲染门禁；尚未进行目标读者试读、全册连续复读或外链终审。

新增来源证据见[GLM-5.3-Flash 架构证据记录](../../research/model-update-2026-09/glm-5.3-flash-source-notes.md)。来源笔记注明未运行 checkpoint/runtime、未独立测量性能，且滚动文档的字段默认值不能替代固定 revision。全套书精修 goal 继续 active，第二十一册后续章节仍待处理。
