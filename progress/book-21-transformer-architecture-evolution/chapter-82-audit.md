# 第八十二章精修审计

日期：2026-11-25

## 诊断与决定

旧稿将 K2-Horizon 模型身份、MoVA 与 FFN 路由、训练分支、服务命令、解析器和硬件性能资料混写，部分证据版本已过时。它把 3.7B dense 作为 36B-A4B 的直接 dense 对照，并将 0.9B 的 MOPD 训练信息与其他规模的架构并列；Uno 又只写成 7B 路线。按主题思想不变重写，保留本章的架构与模型级证据主线，删除服务/runtime 手册式内容和 H200 性能外推。

正文现在区分 3.7B dense sibling、36B-A4B 的前三层 dense/后 45 层 MoVA 与 FFN MoE，以及只在 0.9B/7B 上报告的 Uno adapters。把模型级 dense 对照固定为 32B，并明确它不能隔离 MoVA 的单项因果贡献。MoVA、FFN MoE、Grouped RMSNorm、attention gate、长上下文配置与训练经历、KV 结构账本和 Ψ-Spec 验证各自落在对应小节；MOPD 不迁移为 36B 架构事实。

## 研究与证据边界

主要来源为 IFM 作者报告 arXiv:2611.21003v1、36B 与 3.7B 官方模型卡/固定配置、36B 固定实现 revision，以及 Uno 原论文 arXiv:2609.04010v1。模型参数分别按 total、backbone 与 active backbone 口径呈现；实现结论限定到固定 revision，训练/效果数字标为作者报告，KV 数字标为结构推算。来源版本、支持范围和未支持外推见[K2-Horizon 研究记录](../../research/book-21-transformer-architecture-evolution/k2-horizon-architecture-and-uno-evidence-2026-11-25.md)。

## 修改与同步

已按[第 82 章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/82-K2-Horizon-Dense-MoVA与Uno.md)重写正文，并同步读者目录、设计目录、BOOK_SERIES、ROADMAP、PAPERS、EXERCISES、INTERVIEW_BANK、GLOSSARY_EN_ZH 和 KNOWLEDGE_GRAPH。Uno 小节补充了逐位置验证、首次拒绝后的残差补采样与整段全接受时的 bonus token 条件。

## 静态核对与遗留项

正文、大纲与两份目录的 13 个二级标题、35 个三级标题名称、层级和顺序一致；两份目录中的本章链接均能解析。MathJax 源码有 10 组块公式，块级与行内定界符均闭合；手工核对了分组归一化上界、MoVA 缩放权重、参数形状、96/72 GiB KV 静态估算及 Ψ-Spec 正残差分布。正文无代码块或 Mermaid。`git diff --check` 通过。

GitHub 页面尚未实际查看，故公式的 GitHub MathJax 视觉验收未完成；外链终审、目标读者试读与第二十一册连续复读仍属全册门禁。未运行测试、代码、模型或 benchmark；未构建或更新 PDF，也未改 `plan.md`。

## 交接

第 82 章完成首轮正文精修，第二十一册第 1—82 章已完成首轮审阅与修订，第 83—95 章共 13 章待精修。下一入口为第 83 章《Qwen3.8：Qwen3.5 前置、QSA、Gated Residual、N-gram Embedding 与 Muon》。全套书精修 goal 继续 active。
