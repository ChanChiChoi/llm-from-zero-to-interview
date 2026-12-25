# 第七章难例、合成知识与行为评测设计证据

## 研究问题

如何把项目中观察到的错误、尚未覆盖的后训练目标和人为扩展的知识/角色/安全需求，转成可复核、可切分、可分流到不同训练与评估流程的挑战样本？本记录只支持样本设计与验证方法，不替项目定义生产政策，也不证明本地模型效果。

## 来源与可支持的实践

1. **OpenAI Evaluation Best Practices**  
   <https://developers.openai.com/api/docs/guides/evaluation-best-practices>  
   指南建议从边缘场景、输入多样性和复杂交互检查模型，包括多意图、拼写变化、上下文长短、工具误用、系统指令冲突以及人工评分校准。可支持本章设计有对照的挑战切片，并把人工审核纳入评测；不支持本地样本比例、门槛或训练有效性的结论。

2. **OpenAI Cookbook: Realtime Eval Guide**  
   <https://developers.openai.com/cookbook/examples/realtime_eval_guide>  
   示例建议先建立小型人工审核种子集，优先追求覆盖而非堆数量，平衡正负案例并标记数据切片；也示范从观察到的失败复现、标注并扩展评测集。文中提及的具体数量及单一客户案例表现只属于该示例，不作为普适样本量或成功率目标。

3. **Anthropic: Building strong safety evaluations**  
   <https://www.anthropic.com/research/building-strong-safety-evaluations>  
   该研究提醒，完全虚构的情境可能不够真实；若没有生产使用数据，可从公开数据、红队记录、事件或访谈构造测试，并按实际语言、产品和工具环境校准难度、检查投机路径、复核评分器。它还强调预先写清比较、指标和切片。此为一个实验室的安全评估经验，不构成本项目的固定样本量或验收阈值。

4. **NIST AI 600-1, Generative AI Profile**  
   <https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf>  
   数据来源、provenance 和测试/评估数据适用性应被核验；狭窄或个别评估结果不宜外推，安全风险需要持续测量。该文件是自愿风险管理框架，不会给出本项目零售流程规则或指标阈值。

5. **Anthropic: Automated Subtle Emergent Misalignment Research**  
   <https://alignment.anthropic.com/2026/automated-em-search/>  
   受控研究中，安全问题可被置于虚构/角色扮演的上下文里，简单字面过滤未必覆盖上下文变化。这里只用它提醒挑战设计加入上下文包装与良性邻接请求；不能据此推断同样现象会出现在 Qwen、ABCD 或本项目 checkpoint。

## 本项目使用边界

- 第七章新增的物流门槛、时间戳、用户偏好和引用注入均由本项目手工合成；来源仅是带版本的练习知识或项目角色/安全草案。
- 合成样本是用于提出和审核问题的候选材料，未审核不具备训练、开发评估或保留评估资格。
- 外部资料支持 provenance、边缘案例、正负对照、难度校准和人工复核的实践依据；具体样本、expected behavior、阈值及 split 仍属于本项目决定。
- 目前没有用这些样本运行任何模型、SFT、偏好优化、安全评估或红队流程；不能报告能力提升。
