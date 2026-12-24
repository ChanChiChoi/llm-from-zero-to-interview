# 第 36 册：Omni 原生多模态模型与实时交互

**灵感定位**：研究能够接收多种模态并生成文本、语音或媒体内容的统一模型系统，以及实时、流式或全双工交互方式。重点是输入、内部处理、输出和时间状态如何协同。

**可以展开的内容**：

- 按具体模型版本整理输入/输出模态、混合输入、流式能力和明确限制；“Omni”名称本身不是能力证明或统一架构。
- 多路媒体输入、时间戳和跨模态对齐；共享模块与专用模块的组织方式。
- 理解、推理、文本/语音/媒体生成及其联合训练和评估。
- 流式状态、首包延迟、打断、轮次切换、全双工和感知/生成并行。
- 端到端多模态交互案例，并拆分任务质量、时间对齐、延迟和系统成功率。

**与相邻候选的区别**：本册研究一体化多模态交互系统，不等于把所有图像、视频和音频生成算法再写一遍；与第 32 册的输入理解、第 33—35 册的单一媒体生成方向要有清楚边界。

**灵感来源**：GPT-4o System Card（https://cdn.openai.com/gpt-4o-system-card.pdf）、Qwen3-Omni Technical Report（https://arxiv.org/abs/2509.17765）、Qwen3.5-Omni Technical Report（https://arxiv.org/abs/2604.15804v2）、Qwen3-Omni 官方仓库（https://github.com/QwenLM/Qwen3-Omni）、Gemini Omni Flash Model Card（https://deepmind.google/models/model-cards/gemini-omni-flash/）。这些来源各自说明特定版本的公开能力，不能由产品名称推断统一能力或内部架构。
