# 第三十七章《RWKV：RNN 式状态与 Transformer 式训练》精修审计

## 范围与诊断

按全套书精修的主题重写要求，保留章节名称、路径和目录位置。旧稿有 27 个 H2，RWKV-4 的 WKV 教学式与代码遗漏 key 的指数权重和当前 token 的指数 bonus，并把 bonus 当成线性系数；旧递归还没有交代归一化分母和稳定化状态。正文将 RWKV-4/后续矩阵状态版本合并为一个含混的“RWKV 类”公式，另外多节重复服务状态生命周期、snapshot、跨请求隔离、长序列测试和通用检索/选型建议，与第六册、第二十四册及本册第 42—45 章的职责交叠。

先按 02a 形成六节结构，再重写主题正文。新主线为设计目标、v4 block 信息流、精确 WKV 及状态递归、训练/生成的两种执行形态、v5—7 版本演进、固定状态与 v8 边界。结构见[第三十七章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/37-RWKV状态与训练.md)。

## 研究与内容

来源阅读位置和证据边界见[RWKV 状态与训练形态研究记录](../../research/book-21-transformer-architecture-evolution/rwkv-state-training-evolution-2026-11-23.md)。依据 RWKV-4 原始论文 §3.1—3.3、附录 D，保留逐通道 key/decay/bonus 归一化式、numerator/denominator 递归、受辅助指数重标度的数值状态，以及 time-parallel 投影和 WKV 扫描依赖。依据 COLM 2024 Eagle/Finch 论文区分 v5 的每头矩阵状态/固定衰减和 v6 的输入依赖 token shift/decay；依据 COLM 2025 RWKV-7 论文说明广义 delta 状态更新、移除 key、ICL rate 和 replacement key。作者讲解文和 CUHK Fall 2025 讲义用于核对教学组织；官方 wiki/作者页面仅支持截至 2026-11-23 对 RWKV-8 的实验性资料描述。

正文不从固定状态维度推出泛化检索必然失败或成功，不把并行训练说成位置彼此独立，也不把 RWKV-7 的形式化语言结果扩展为一般语言模型性能主张。删去通用服务生命周期、状态恢复演练和玩具代码；具体跨架构选型及检索系统由既有章节承接。

## 配套同步

第二十一册目录已添加结构大纲链接和 37.1—37.6 标题。新增练习 31AP、面试题 31AM；PAPERS.md 的 RWKV 条目现链接 v4、v5/6、v7 论文与研究记录；KNOWLEDGE_GRAPH.md 增加 RWKV 版本演进及状态维度关系。术语表已有 RWKV 和 Delta Rule，未重复新增。

## 验收与遗留

正文 H2 37.1—37.6 与大纲及目录标题、顺序一致。正文有 3 个顶格 math 围栏；手工复核 RWKV-4 历史项指数、当前 bonus、分母与后续状态更新之间的区别，及 RWKV-7 每头矩阵状态的乘法维度和各符号定义。正文没有代码或图表。新增目录、大纲、研究、PAPERS、练习、面试题与本审计的本地目标均可定位；31AP 与 31AM 各唯一；git diff --check 通过。

GitHub MathJax 实际渲染尚未验收，故公式门禁仍开；本地源码与数学含义检查不能替代目标平台逐式视觉确认。目标读者试读、第二十一册连续复读及外链最终逐条复核留待全册门禁。

未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建；不更新 PDF 或 plan.md。第二十一册第 1—37 章已完成首轮修订，第 38—95 章共 58 章待精修；下一入口为第三十八章《RetNet：Retention 机制与并行/递推统一》。全套书精修 goal 继续 active。
