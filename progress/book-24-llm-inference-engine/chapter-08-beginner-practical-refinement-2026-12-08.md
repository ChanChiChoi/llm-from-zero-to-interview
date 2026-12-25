# 第二十四册第八章：面向初学者的实战精修

## 本轮范围

- 直接改写 `book-24-llm-inference-engine/chapters/08-实现greedy-topk-topp-temperature-sampling.md` 原章节，不创建独立精修稿目录。
- 按“主题思想不变重写”执行：保留有效大纲的章节标题、顺序和中心思想，重新组织正文解释。
- 核心目标：让初学者能沿一轮 decode 解释候选分数如何变成 token，并能就候选过滤、请求参数、复现条件与排障方法和资深工程师讨论。

## 原正文诊断

原正文很快进入 logits、softmax 和策略定义，虽有片段代码，但读者缺少同一组候选从分数、温度变换、候选过滤、重新归一化到抽样结果的完整执行轨迹。top-k/top-p 的区别、组合顺序和“越随机是否越好”等工程判断主要停留在概念总结；`temperature=0`、默认参数及 seed 的描述也需要明确区分教学接口与具体框架版本。原文没有把 batch 行、request ID 和请求采样配置的对应关系落实到可操作的排查步骤。

## 重写决定

- 用推理助手处理压测延迟偏高的请求作为贯穿情境；候选 token 概率与抽样值明确标为教学数据，不冒充模型结果。
- 先讲本轮输入、候选和输出，再给公式；温度、top-k 和 top-p 均用同一候选表追踪状态变化。用具体数值说明过滤后重新归一化，以及 top-k/top-p 次序为何会改变候选集合。
- 提供输入形状明确的单步 sampler，实现温度为零时转 greedy、候选过滤和随机抽样；说明它是静态审阅的教学实现，不包含生产引擎的 penalty、结构约束、停止条件、按行异参或 GPU 优化。
- 面试/工程部分转向任务评估、请求参数对齐、首个不同 token 排查、batch 与复现边界；不提供无条件适用的“最佳参数”。
- 代码保留在章节中，按本轮未执行情况标注“静态审阅，未运行”。

## 本轮研究及证据范围

正文事实与讲法于 2026-12-08 重新联网核对。研究记录追加在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“greedy、temperature、top-k、top-p 与可复现性”部分。

- Transformers 当前 generation 文档：`do_sample` 区分 greedy 与 multinomial 路径；temperature/top-k/top-p 的说明用于当前参数口径，不外推为其他框架语义。
- vLLM stable SamplingParams 与 reproducibility 文档：用于核对当前请求参数、零温度、top-k/top-p 关闭值和复现边界；结论限制到所查版本。
- PyTorch `torch.multinomial`、Generator、数值精度和 deterministic algorithms 文档：用于核对抽样输入约束、generator 入口和数值确定性边界。
- Holtzman 等人的论文用于 nucleus sampling 的提出动机与原始实验边界；LLM/VLM 课程页面用于候选分布的逐步教学组织，不用于支撑通用质量结论。
- 未在模型或 GPU 上测量回答质量、延迟、成本或跨请求复现情况；教学概率、温度换算结果和随机抽样值不属于实测。

## 验收与遗留项

- 章节标题及小节层级与当前 02a 大纲完全一致；本轮未改变标题结构。
- `git diff --check` 通过；章节代码围栏为 10 对；未发现所改正文、研究记录或本交接记录中的行尾空白。
- 公式源码与数学含义已按当前表达复读，块公式使用 `math` 围栏；实际平台渲染仍待目标阅读页可访问时核验。当前本地修改尚未发布，不能标为 GitHub 渲染通过。
- 本轮未执行示例代码、测试、模型推理、benchmark 或 PDF 构建；所有代码块均标为“静态审阅，未运行”。
- 本章完成后继续按原目录顺序处理第二十四册第九章及之后章节，不以旧进度条目决定跳章。
