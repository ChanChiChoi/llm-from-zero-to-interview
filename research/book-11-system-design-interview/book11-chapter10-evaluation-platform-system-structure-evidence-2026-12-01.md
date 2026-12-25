# 第十一册第十章：评估平台正文研究证据

核验日期：2026-12-01。范围是面向系统设计读者解释评估目标、样本、执行尝试、轨迹、评分器、比较结果、回归门禁与线上回流。读者需理解基本服务、队列、数据库和模型调用；正文不承担完整统计学或评估算法课程。

## 运行对象与一次评估的记录链

### Anthropic：Demystifying evals for AI agents

- 来源：[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，Anthropic Research，2026-12-01 访问。
- 阅读范围：页面中 eval 的 task、trial、grader、transcript/trace、outcome、evaluation harness 定义，以及评估开发循环相关章节。
- 来源支持：任务含输入和成功标准；同一任务的每次尝试是一次 trial；任务可由多个 grader/check 评分；trace 是该次尝试的交互记录；outcome 是环境的最终状态；harness 运行任务、记录过程、评分并汇总。作者特别用“回答声称已订票”与数据库中是否真的存在预订对比，说明最终文本与环境结果不是同一证据。
- 证据等级：source-backed（作者对其 Agent 评估实践和术语的说明）。
- 边界：该文讨论 Agent 评估实践，不规定所有应用必须采用相同对象名或字段；trace 只应记录调试和核验所需的信息，不能把保存模型隐藏思维过程当作通用平台要求。

### MLflow：评估数据集和回归测试

- 来源：[Building MLflow evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/)与[Regression Testing and CI/CD](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing/)，官方滚动文档，2026-12-01 访问。
- 阅读范围：当前页面的数据集用途、trace/手工样本来源、数据集比较、回归测试与数据集评估的区别，以及 CI 中保存运行记录的示例。
- 来源支持：文档展示从历史 trace 和手工例子形成评估数据集；把已知失败转成回归检查；区分“在一组样本上测量总体质量”和“阻止某个已知失败行为再次出现”；当前 datasets 文档注明需要 SQL tracking backend，不能用于 FileStore。
- 证据等级：source-backed（产品当前文档直接支持其公开功能和工作流）。
- 边界：文档随产品更新，接口与 backend 条件需按部署 release 再确认。框架示例不证明样本代表真实使用、评分器正确或 CI 运行足以推断总体质量。正文只借鉴记录链与两种评估问题的区分，不把 MLflow 当成唯一选型。

### UK AI Safety Institute：Inspect AI Tasks

- 来源：[Tasks – Inspect](https://inspect.aisi.org.uk/tasks)，UK AI Safety Institute 官方框架文档，2026-12-01 访问。
- 阅读范围：Task 组成及 dataset、solver、scorer 的当前页面定义。
- 来源支持：Inspect 将 task 描述为至少由数据集、solver 和 scorer 构成的评估配方，可加入其他选项。
- 证据等级：source-backed（指定框架公开接口的当前文档）。
- 边界：这解释框架如何组织评估，不证明该任务构造或 scorer 对任何业务目标有效；页面是滚动文档，具体 API 需按使用版本确认。

## 裁判和统计比较

### Zheng 等：LLM-as-a-Judge

- 来源：[Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)，NeurIPS 2023 Datasets and Benchmarks Track。
- 阅读范围：论文关于单答案评分、成对比较、参考答案辅助评分、位置偏差、冗长偏差、自偏好、限制及交换答案顺序等章节。
- 来源支持：论文定义不同裁判任务形式，并在其测试的模型、问题和设置中报告位置偏差、冗长偏差和自偏好等局限；作者测试交换答案顺序等缓解方法。论文也报告特定 MT-Bench/Chatbot Arena 设置中的人类与 GPT-4 判断一致率。
- 证据等级：source-backed（同行评审论文中的作者实验）。
- 边界：这些实验的模型、数据、prompt 和人类标注设置不能直接代表当前裁判或企业任务。正文只据此说明“裁判需要校准并设计偏差检查”，不把论文中的一致率外推为通用裁判准确率，也不声称交换顺序可以消除所有偏差。

### SciPy bootstrap 文档

- 来源：[scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)，SciPy v1.18.0 Manual，2026-12-01 访问。
- 阅读范围：bootstrap 基本流程、置信区间含义和 paired 参数说明。
- 来源支持：文档描述从观测数据有放回重采样、逐次计算目标统计量并据重采样分布形成区间；paired=True 时，多组输入共享同一组重采样索引。
- 证据等级：source-backed（统计软件接口和文档描述）。
- 边界：软件文档不替代抽样设计或区间方法选择。成对重采样适用于同一批样本的配对差值；任务样本的代表性、样本独立性、重复随机 trial 的层级结构仍需单独判断。置信区间不是“新版本未来每次都在该区间内”的保证。

## 风险、遥测与治理材料

### NIST AI 600-1

- 来源：[Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile](https://doi.org/10.6028/NIST.AI.600-1)，NIST AI 600-1，2024-07。
- 阅读范围：生成式 AI 风险管理框架的目的与生命周期风险管理建议。
- 来源支持：该文件为 NIST AI RMF 的生成式 AI Profile，提供风险识别、治理和管理实践的参考。
- 证据等级：source-backed（官方治理文件）。
- 边界：框架不替具体客服系统决定容忍阈值、发布门槛或统计样本量；业务需基于场景、损害和法规另行作出决定。

### OpenTelemetry 信号

- 来源：[OpenTelemetry Documentation](https://opentelemetry.io/docs/)、[Traces](https://opentelemetry.io/docs/concepts/signals/traces/)，2026-12-01 访问。
- 阅读范围：trace、metrics、logs 的公开概念说明。
- 来源支持：OpenTelemetry 文档将 traces、metrics 和 logs 作为遥测信号；trace 用关联的 span 呈现跨组件操作过程。
- 证据等级：source-backed（开放遥测框架官方文档）。
- 边界：遥测关联能帮助定位一次评估运行在哪个服务或步骤失败，但不能验证 ground truth、证明 grader 有效或决定数据留存策略。trace 属性和事件约定会演进，正文不将试验中的 GenAI 专用字段写成稳定 API。

## 本章使用方式与待核边界

正文采用“衡川客服助手 v11 与 v12 比较”作为教学合成案例，并用一次退款失败走查 target → sample → run/trial → trace → grader → report → release decision。系统对象链综合了 Anthropic 与 Inspect 对评估任务/执行/评分的表达；数据集到已知回归用例的工作流参考 MLflow 当前公开文档。所有版本号、分数、成本和门槛均为教学假设。

不把框架字段或厂商平台作为架构必需，不把某个公开 benchmark 的成绩等同于企业应用质量。正文中的不确定区间只是解释如何表达样本估计，不代表特定统计设计对所有评估数据都有效。若将来提供真实业务数据、目标用户或生产日志，必须重新核对隐私和采样条件。
