# DeepSeek V4 Flash Vision Exp 模型身份与架构证据

研究日期：2026-11-25。研究问题：`DeepSeek-V4-Flash-Vision-Exp` 的发布名、API 请求 alias、当前服务版本、图像 token 预算和公开架构资料是否指向同一个对象？目标读者已了解 Transformer、视觉编码器和 API/benchmark 的基本概念。本记录保存本轮外部事实和证据边界；章节组织与采纳取舍见 `progress/book-21-transformer-architecture-evolution/chapter-85-audit.md`。

检索词包括 `DeepSeek V4 Flash Vision Exp release`、`deepseek-v4-flash-vision-exp retired served model`、`DeepSeek Vision API image token budget 384 1024`、`LLM API model version drift reproducibility paper`、`reproducible LLM evaluation model version harness notes`。并行查阅 DeepSeek 官方发布/更新/API 页面、ICLR 论文和工程评测讲解文章。外部文章只用于组织可复现性说明，不作为 DeepSeek 模型行为证据。

## DeepSeek 官方身份与路由资料

| 来源 | 核验到的事实 | 支持范围与边界 |
|---|---|---|
| [DeepSeek-V4-Flash-Vision-Exp Release（2026-08-21）](https://api-docs.deepseek.com/news/news260821/) | 将 Vision-Exp 描述为实验性多模态模型，调用名为 `deepseek-v4-flash-vision-exp`；公告描述混合文本/图像输入、Chat Completions/Messages/Responses、base64/URL/Files，并称每张图计费 token 上限为 384。公告称其多模态 Agent 能力接近 Opus-4.8。 | 支持“发布方于该日公开了这些 API/能力与 benchmark 主张”；未提供可重建 Vision-Exp 结构的技术报告或固定 checkpoint/config。比较宣传语本身不是独立评测结论。 |
| [DeepSeek API 更新日志](https://api-docs.deepseek.com/updates/) | 2026-09-10 发布 V4.1-Flash，称其原生支持视觉；旧 V4 Flash 和 Vision-Exp 名称被退役，并作为兼容名临时路由至 V4.1-Flash。2026-10-17 更新将 V4.1-Flash 更新为 1017，API 调用名继续使用 `deepseek-flash`。 | 支持发布方披露的版本和兼容路由时间线；不证明 Vision-Exp 与 V4.1-Flash 结构相同，不说明旧实验 checkpoint 的去向。 |
| [DeepSeek Vision Guide](https://api-docs.deepseek.com/guides/vision/)（2026-11-25 查阅） | `deepseek-v4-flash-vision-exp` 仍被接受，但标记为 retired，文档称其请求由最新 Flash 服务。当前规则说明图片按尺寸 resize，单图最多 1024 tokens；`detail` 字段有低/高/原始/自动处理语义。 | 支持当前 API 图像处理和路由说明，受查阅日期约束；不是视觉 encoder、patch 布局或 Vision-Exp 历史权重的架构证据。 |
| [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing/)（2026-11-25 查阅） | 当前 `deepseek-flash` 的 Model Version 列为 DeepSeek-V4.1-Flash-1017；旧 `deepseek-v4-flash` 与 `deepseek-v4-flash-vision-exp` 仍被接受，但文档称旧模型已退役、请求由 1017 服务，并按 Flash 价格计费。 | 支持该日期的产品目录和旧 alias 当前服务声明；不构成永久路由保证，也不说明每个请求响应中会返回何种 checkpoint fingerprint。 |

### 图像 token 数值口径

8 月发布公告的“每图最多 384 token”出现在当时的计费说明中。当前 Vision 指南则描述按图像尺寸 resize 后计入 token，并给出单图最多 1024 tokens 的上限。两份规则属于不同时间点的 API 处理/计费文档，不能把差值直接解释为架构变化、视觉 patch 数增加或模型内部输入序列长度改变；来源没有给出两套数字与内部视觉 token 的一一映射。

## 架构资料的对象范围

- [DeepSeek-V4.1-Flash Technical Report v1](https://arxiv.org/html/2609.19969v1) 描述 2026-09 发布的 V4.1-Flash，包括其视觉路径。报告对象不同于 2026-08 的 Vision-Exp 实验发布名。
- [DeepSeek-V4.1-Flash-1017 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) 与 [1017 固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json)提供 1017 对象的公开资料；与原始发布配置的结构字段比较及限制详见[第 81 章架构证据记录](deepseek-v4.1-flash-architecture-evidence-2026-11-25.md)。
- 在本轮查阅的 DeepSeek 官方公告和 API 文档中，未找到 Vision-Exp 的独立技术报告、固定 checkpoint/config revision 或可据以复原内部结构的资料。此结论仅表示这些核验来源未披露该信息，不证明其他未查资料中不存在相关实现或材料。

## 评测与版本复现背景

| 来源 | 用途 | 使用边界 |
|---|---|---|
| [Log Probability Tracking of LLM APIs（ICLR 2026）](https://openreview.net/pdf?id=hFxivbAgVP) | 研究托管 LLM API 的行为变化检测；论文讨论服务模型、软件和硬件实现可能随时间变化，并提出以 log-probability 监测小幅变化。可用于解释为何评测记录需要绑定日期与模型版本。 | 这是 API 变化检测的一般研究，不证明 DeepSeek 的某个具体版本变化或 Vision-Exp 路由。本文未实现其检测方法。 |
| [Reproducible LLM Evaluation for Engineers: 4 Components and MLflow](https://mlflow.org/articles/llm-evaluation-harness/)（2026-09-10） | 工程教程建议保留模型版本字符串、evaluation date、prompt/template、数据和 API endpoint 等评测条件；可借鉴为本章身份账本的组织方式。 | 厂商工程文章，不作为 DeepSeek 模型事实、benchmark 结果或普遍效果的独立证据。 |

DeepSeek 更新日志还为部分 2026-08-21 Agent benchmark 条目标注 DeepSeek Harness minimal、max effort、top-p、temperature 等条件，并说明 ApexBench/Agents' Last Exam 的文本模型忽略多模态输入。发布方分数仍对应其报告设置；本轮未获取逐样本原始日志、独立复现或可以分离视觉架构贡献的消融。来源：[DeepSeek API 更新日志](https://api-docs.deepseek.com/updates/)。

## 后续核验条件

若后续发布 Vision-Exp 固定权重、配置或技术报告，应重新核验其与 V4.1-Flash-1017 的结构关系；若 API 文档更改旧 alias 或图像 resize/token 上限，应更新日期账本。公开路由、能力表述、benchmark 结果和架构事实继续分开记录，不从 alias、token budget 或整体分数反推未公开组件。
