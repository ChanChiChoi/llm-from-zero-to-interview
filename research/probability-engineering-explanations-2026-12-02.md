# 概率与语言模型工程讲解锚点核验

**检索日期：** 2026-12-02

**适用正文：** 第十三册第二章

**范围：** 条件分布、解码参数、校准、语义置信度和 DPO 的工程解释边界。

## 核验结果

| 发现 | 来源与证据范围 | 用于正文时的边界 |
| --- | --- | --- |
| 发现 | 版本/来源与证据范围 | 证据等级 | 用于正文时的边界 |
| --- | --- | --- | --- |
| 生成阶段的 greedy 与采样模式由配置共同决定；temperature、top-k、top-p 是输出 logits 的处理参数 | Hugging Face Transformers main GenerationConfig 文档，2026-12-02 查阅；列出 `do_sample`、temperature、top-k、top-p 等字段，并说明 generation config 可提供默认值。 | A：官方 API 文档 | 当前文档不代表所有模型服务的默认配置；上线排障应记录模型、框架版本、有效配置和自定义 logits processor。 |
| DPO 用偏好对和相对 reference 的策略概率比值构造优化目标 | Rafailov et al., NeurIPS 2023 原论文；给出 Bradley–Terry 偏好假设、策略与参考策略的重参数化及 pairwise 损失。 | A：原始研究论文 | 推导依赖论文中的偏好模型与优化设定；偏好胜出不等于事实被证实，也不保证其他任务质量普遍提升。 |
| Temperature scaling 可作为分类概率的后处理校准方法 | Guo et al., ICML 2017 原论文；在图像和文档分类设置中评估温度缩放。 | A：原始研究论文 | 论文实验对象不是通用 LLM 服务；本章只把它作为校准方法入口，要求在目标任务的留出数据上重测。 |
| 语义置信度与单 token 概率是不同的测量对象 | Nakkiran et al., ICLR 2026 会议论文；引入依赖答案等价类的采样式 B-calibration，并在论文覆盖的问答任务、模型和回答设置下研究语义校准。 | A：会议论文 | 结果依赖采样、回答类别归并、数据分布及模型设置，不代表任意单次长回答都具备可靠的事实置信度。 |

## 来源

- Hugging Face Transformers, GenerationConfig: [官方文档](https://huggingface.co/docs/transformers/main_classes/text_generation)
- Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*: [原论文](https://arxiv.org/abs/2305.18290)
- Guo et al. (2017), *On Calibration of Modern Neural Networks*: [原论文](https://arxiv.org/abs/1706.04599)
- Nakkiran et al. (ICLR 2026), *Trained on Tokens, Calibrated on Concepts: The Emergence of Semantic Calibration in LLMs*: [会议论文](https://openreview.net/pdf?id=0sCyk9Tr5J)

## 未验证范围

本轮没有在目标模型服务或硬件上测量概率、校准、采样质量、延迟或成本；也没有执行章节中的 Python 示例。文档和论文只支持各自列出的接口语义与实验条件，不能替代目标运行环境的评估。
