# 第八章《强化学习数学》精修记录（2026-12-02）

## 本章契约

读者应能沿“策略生成动作—轨迹得到奖励—回报与优势形成更新信号—PPO/GRPO/DPO 改变策略—KL/reference 与真实任务评估限制风险”解释后训练，而不把 reward 上升等同于用户任务变好。推理模型/RLVR/GRPO 的完整训练专题仍归第十六册。

## 精修方向与内容

- 保留章节标题、结构、数学结论和原有训练案例，直接在原章节文件内部精修。
- 用合同续期问答和两个回答的偏好比较作为贯穿情景；在 SFT、MDP、策略、回报、value、TD/GAE、PPO、KL、reward model、DPO 和评估公式前先说明读者会遇到的实际问题。
- 组合“端到端过程锚点 + 数值手算锚点 + 公式锚点 + 代码跟读锚点”：明确公式的输入来自哪一步、结果会进入哪一步，不用删去数学推导来换取浅显。
- 增加资深工程师面试演练，要求从 reward proxy、采样轨迹、终止/截断、ratio、reference/KL 和独立任务评估排查 reward 上升但质量下降。
- 核对 PPO/GAE 原始论文、DeepSeekMath v3 和 DeepSeek-R1 v2；正文继续区分论文层面的组内标准化和具体 trainer 在 std、mask、归约及零方差处理上的实现差异。研究来源见 `research/book-13-math-foundations/rlhf-grpo-mathematical-engineering-evidence-2026-12-02.md`。

## 涉及文件

- `book-13-math-foundations/chapters/08-强化学习数学.md`
- `research/book-13-math-foundations/rlhf-grpo-mathematical-engineering-evidence-2026-12-02.md`

## 静态检查记录

- 对本章和两份记录执行 `git diff --check`，并检查代码围栏、相对链接、章节标题及尾随空格。
- 不运行章内 Python 示例，不执行测试或构建。
