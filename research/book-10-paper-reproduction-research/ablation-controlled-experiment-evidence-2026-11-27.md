# Ablation 与受控实验的研究证据锚点（2026-11-27）

本记录整理第十册第五章本轮核对的设计方法、工程经验和论文案例。章内 RAG、verifier 与统计演算中的数值若未明确绑定论文，均为教学构造，不代表真实模型或产品实测。

## 实验目标与变量角色

- Google 的 [Deep Learning Tuning Playbook：A scientific approach to improving model performance](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific)建议先用可运行的基线配置，再按一轮一个目标逐步改进，并以充分证据决定是否采纳复杂度。它区分 scientific hyperparameters（本轮要研究其影响的因素）、nuisance hyperparameters（公平比较时需要合理优化的因素）和 fixed hyperparameters（本轮保持不变、同时限制结论范围的因素）。变量角色取决于当前研究问题；指南自身假设训练流水线已正常运行且有足够算力开展多次任务，因此不应把该流程写成所有团队都能承担的资源要求，也不构成对大模型性能提升的保证。

## 因子设计与运行资源

- NIST/SEMATECH [实验设计选择指南](https://www.itl.nist.gov/div898/handbook/pri/section3/pri33.htm)明确设计要依照比较、筛选或响应面等目标及因素数量选择；因素多时，完整组合成本快速增加。[两水平全因子设计](https://itl.nist.gov/div898/handbook/pri/section3/pri333.htm)需要 `2^k` 个组合，五个及以上因素时指南建议考虑分数因子或 Plackett–Burman 筛选。此为通用工程统计方法，不是大模型实验的固定处方。
- NIST [分数因子设计建模说明](https://www.itl.nist.gov/div898/handbook/pri/section4/pri43.htm)要求在筛选设计中根据 alias structure 判断哪些主效应和交互可被区分；若重要交互与主效应混淆，就不能单独归因。确认实验、foldover 或增加针对性运行可能拆分混杂，成本与结论精度需共同考虑。

## 推理 verifier 的可比性实例

- Lightman 等人的 [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)比较 outcome 与 process supervision。论文说明其大规模训练数据并非直接可比，受 active learning、错误答案采样比例及数据规模等因素影响；受人工标注成本限制，作者进一步用较小模型和大 PRM 生成的监督做 surrogate ablation，并在相同数据基础上只改变监督方式。这是一个具体的控制设计示例，而非所有 verifier 或任务都适用的结果。论文主结果绑定 MATH 任务、相应数据、生成器与 best-of-N 选择协议，不能外推成“过程监督普遍更强”。

## 教学边界

- 章节中的 RAG 四格表、reasoning 四条件、配对题目、预算阈值和交互值是构造数字，用于复算设计逻辑。
- 通用设计指南支持如何选择比较、筛选和区组方法；论文支持作者在所述任务中的实施与观察；二者均不证明章内构造方案会在某个当前产品上产生特定收益。
