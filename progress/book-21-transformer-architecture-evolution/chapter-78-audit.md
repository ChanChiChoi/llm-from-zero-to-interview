# 第七十八章精修审计

日期：2026-11-25。范围：第二十一册第 78 章《mHC：用双随机矩阵约束残差流》的章节大纲复核、正文主题思想不变重写及导航/配套资料同步；不处理 PDF。

## 旧稿诊断与写作决定

旧稿把行列和条件讲成泛化的“总量不增不减”，并曾将 H_post 与 H_res 一并说成双随机；实际只有 H_res 被约束到 Birkhoff 多面体，H_pre/H_post 由 sigmoid 参数化为非负系数，不具备双随机条件。旧稿把“恢复 identity mapping”扩写成各流/整层范数守恒或不会产生、删除信号，未区分残差项与主分支写入；还用 raw 数值矩阵直接归一化的简化代码替代论文的 exp(logits) 起点，并忽略论文 Sinkhorn 迭代次序及有限轮误差。6.7% 也没有牢靠地绑定 n=4 大规模训练实现和系统优化栈。原稿没有现行章内大纲、没有完整解释多流层的一次更新，AttnRes、KDA 等边界也较粗略。

本轮保留 mHC 的残差几何主题，按“标准残差与 HC 的结构变化—跨层残差映射风险—Birkhoff 约束—严格性质与边界—动态参数化与 Sinkhorn—完整层数据流—论文结果—系统代价—相邻机制和后续研究”重新组织。将均值守恒限定于 H_res X；将谱范数至多为 1 解释为非扩张而非恒范数；强调主分支、有限 20 轮 Sinkhorn、其他训练因素不受该矩阵级结论覆盖。删除没有验证、且不能代表论文实现的教学 Python 代码，改用标明教学设定的数值走查。

## 研究依据

核心方法依据为 ICML 2026/PMLR 306 出版信息与 mHC 公开全文 arXiv v2；HC 原始论文用于前序方法定义。参数化、矩阵性质、n=4 训练设置、Table 2 I/O 口径、27B 指标和 Figure 7 增益均记录在[本章研究记录](../../research/book-21-transformer-architecture-evolution/mhc-manifold-constrained-hyper-connections-2026-11-25.md)。研究同时使用了 Ivo Verhoeven 和 Jieqiang Wei 的机制讲解，以及 UC Berkeley Fall 2026 课程第 10 讲；教学组织取其残差路径、增益诊断和系统 I/O 的串接方式，技术事实以论文复核。mHC-lite 与 2026-11-20 提交的 cmHC 仅按预印本作者主张作为后续边界，不视为已独立复现。

## 本轮改动

- 新建[第 78 章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/78-mHC双随机残差连接.md)，按 9 个 H2、26 个 H3 明确每节中心思想、知识范围和跨章职责。
- 重写[第 78 章正文](../../book-21-transformer-architecture-evolution/chapters/78-mhc双随机残差连接.md)。补充一层 HC 映射与 shape、行/列约束的分别含义、Birkhoff 凸包、非扩张/连乘性质、H_pre/H_post 与 H_res 的参数化差别、先列后行 Sinkhorn 的一轮手算、完整两流层的主/残差支路走查、27B 证据边界、残差 I/O 账本和工程优化条件。
- 同步[读者目录](../../book-21-transformer-architecture-evolution/目录.md)与[设计目录](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/目录.md)，补充大纲链接及与正文一致的标题层级。
- 更新 PAPERS.md 的 mHC 正式出版入口和预印本全文，并登记 mHC-lite、cmHC；修订对应练习、面试题和术语定义；在知识图谱补充 H_res 的保证范围、有限步近似及后续混合强度问题。
- 第 84 章旧稿中的 Sinkhorn 示意顺序与 mHC 论文 Eq. 9 不同；本轮不改该模型案例，待按顺序审阅第 84 章时再完整核对其上下文并修正。

## 静态验收和遗留项

- 正文、大纲、两份目录的 9 个 H2、26 个 H3 标题名称、层级和顺序一致。
- 正文与大纲本地 Markdown 链接目标均存在；两份目录的第 78 章正文、大纲链接及 EXERCISES.md 配套链接指向现有文件。
- 正文 12 个 math 围栏成对，行内美元定界符逐行平衡；未发现 operatorname。符号形状、行列条件、残差项守恒范围、有限 SK 数值、Table 2 读写项及训练结果已按记录的来源静态核对。Sinkhorn 一轮结果的两列和约为 0.9011、1.0989；两流完整层在教学设定下从残差项 [8.2, 5.8] 写入主分支 [2.4, 1.6]，得到 [10.6, 7.4]，显示整层流轴总和并不守恒。
- git diff --check 通过。未新增代码块、未运行测试/模型/kernel/benchmark，未构建或更新 PDF，也未改 plan.md。
- GitHub MathJax 页面未实际查看，公式视觉验收仍待完成；PMLR 最终 PDF 与 arXiv v2 未作逐字版本比较；外链逐条终审、目标读者试读与第二十一册连续复读仍属于整册门禁。

下一章为第 79 章《Mistral Small 4：混合推理与 EAGLE/NVFP4 部署》。第二十一册第 1—78 章已完成首轮正文审阅与修订，第 79—95 章仍待精修，共 17 章；全套书精修 goal 继续 active。
