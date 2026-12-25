# 第二十四章精修审计

日期：2026-11-20。

## 任务与读者结果

本次按全书精修执行主题重写，并先用 02a 形成完整修订大纲。保留章名、文件路径与编号位置；因旧稿的小节结构无法承载清晰的章内分工，将 25 个 H2 重组为六节。读者应能从标准因果 attention 推导有限特征 kernel 的求和重排，解释分子与归一化状态如何递推，核对固定维度下的线性复杂度口径，并区分 kernel 替代、softmax 近似和历史信息的访问边界。

## 旧稿问题与内容取舍

旧稿反复讲解 feature kernel、分子/分母、因果状态、状态容量与复杂度，并混入 Performer 随机特征误差、可执行 Python、kernel benchmark、服务回滚/并发和外部检索。正文现按标准注意力对象、核分解、因果状态、复杂度与执行阶段、正值归一化/softmax 关系、固定状态的信息边界组织。删除代码和服务运行时段落；不把“线性”表述为普遍低延迟或整模型定长内存保证。第 25 章现稿仍有线性状态与 Performer 近似的重复内容，待下一轮第 25 章精修时按本次分工收束。

## 研究与证据

新增[线性 Attention 核分解与状态研究记录](../../research/book-21-transformer-architecture-evolution/linear-attention-factorization-state-2026-11-20.md)。核对 Katharopoulos 等人的 ICML 2020 正式出版页及 arXiv v3 §3.1—3.4、公式 (3)、(7)—(12)；用 David Chiang 的 §9.2.1 讲义作教学组织参考；核对 Performer arXiv v4 摘要及 FAVOR+ 章节以界定下一章职责。

正文将重排的精确性限定在所选 kernel；说明指数点积 softmax 的精确特征映射是无限维；用 $S_t$ 与 $z_t$ 两项状态保留归一化后的 query 读取；复杂度明确依赖固定特征宽度，并把特征映射和 Q/K/V 投影、训练反向存储、硬件效率分开。两位置状态演算标明为合成例子，不作为模型结果。

## 同步

- 新建[第二十四章结构大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/24-Linear-Attention基本思想与核技巧.md)，并在第二十一册目录增加大纲链接。
- 新增练习 31AC 与面试题 31Z；术语表新增 Feature Map；知识图谱拆分固定特征状态、FAVOR+ 近似和 Delta Rule 三条关系。
- PAPERS 架构入口新增第 38—39 项，分别指向 Linear Transformer 原始论文与 Performer/FAVOR+，并链接本章研究记录。
- 第二十一册架构审计推进至第 1—24 章完成，下一入口为第 25 章。

## 静态验收与遗留项

- H2 为连续的 24.1—24.6；六个顶格 math 围栏均成对闭合。源码检查未发现 operatorname 命令或圆括号式 MathJax 定界；未含可执行代码、表格或 Mermaid。
- 逐式复核公式定界、TeX 括号/矩阵列、变量和索引范围、因果前缀、$S_t/z_t$ 的 $d_v\times r$ 与 $r$ 形状、标量分母，以及合成例子的中间量。最终输出 $(1,2)^{\mathsf T}$ 与设定的两个等权 value 一致。
- 正文、目录与大纲涉及的 7 个本地目标（第 10、11、20、25、29、30 章及本章大纲）均存在；研究记录和本章审计目标均可定位。练习 31AC、面试题 31Z、术语 Feature Map 与 PAPERS 第 38—39 项各在相应索引位置唯一。
- git diff --check 通过。以上是源码和静态链接检查；GitHub 页面尚未逐式查看，本章 MathJax 实际渲染未验收，不能标记为渲染通过。目标读者试读、外链终审及第二十一册连续复读仍留给后续全册门禁。
- 未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 plan.md。

下一步：精修第二十五章《Performer、Linear Transformer 与注意力近似》，保留随机特征、FAVOR+ 和误差分析为其主线。
