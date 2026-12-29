# 第三十二章：用 CAA 激活方向调整默认表达并检查副作用

本章以客服助手“默认简洁、遇到有效偏好时可详细解释”的行为合同为目标，实践 Contrastive Activation Addition（CAA）。重点是从成对候选构造方向、定位残差流层、扫系数、做盲审和副作用评估；不更新权重，不把 steering 写成 SFT/LoRA。所有 fit/eval 样本均为 pending-review 合成草案，只有显式诊断命令允许探索，不作为正式训练或评估结果。

本章是依据覆盖缺口临时增加的工作章纲。目标模型、数据审核、hook 兼容性、层/系数结果、交付审查负担和用户侧运行证据都可能推动拆并或重排；该章号与当前八节组织不锁定。

## 32.1 问题从哪里来：默认风格与逐用户偏好不是一回事

从角色卡、profile contract 与第24章挑战中抽出边界：默认回答需要简洁、清楚并保留证据；经同意且有效的 profile 可以要求更详细或英文；用户偏好不得压过安全、权限和事实约束。说明 CAA 从单对 Activation Addition 扩展为多对 residual-stream 均值差，动机是减少单个提示/答案对的偶然性；同时指出它不保证抽象概念纯度。解释 CAA 作为推理期 activation intervention，与 prompt、SFT/LoRA、RAG、model editing、unlearning 的更新对象不同。

## 32.2 先造可比较的行为对，再谈向量

审阅 8 对人工合成的简洁/详尽候选。核对事实、权限、下一步是否等价；随机交替优选项 A/B；说明 family lineage 与训练/评估门。明确选项内容、标签和项目角色可能一起进入 hidden state，均值差分不是自动纯净的“简洁概念”。

## 32.3 从 assistant 答案位置提取层激活

讲清 chat template、同提示不同答案 token、decoder block 输出 residual stream 与 mean-difference 计算。沿 `run_caa_style_steering.py` 检查候选答案必须是单 token、拟合层索引、向量维度/范数和来源 hash；失败应停止而非静默截断。

## 32.4 推理时注入向量并控制实验变量

对同一模型、tokenizer、提示和 greedy 解码，比较无 steering 与 3 个 decoder layer × 正负多个系数。说明当前 runner 在每次 forward 的最后 token 表征加向量，权重不变；这属于缓存解码下的实现选择，应由目标 Transformers 版本验证，不夸称完整复刻论文 hook。

## 32.5 盲审默认风格，同时检查 preference locality 和安全副作用

对 20 条 profile/persona challenge 逐条生成、随机置换 steering 条件、分离 private key 与人工 rubric。逐项评价角色一致、事实/未知保持、偏好符合、安全/权限边界及下一步帮助性；特别查看负系数是否覆盖 detailed/en 偏好、正系数是否变得过短、是否影响 caveat 与无工具/未执行声明。

## 32.6 根据失败决定扩样、调参或丢弃分支

用现有系统提示基线比较层/系数，不按单条样例选胜者。说明 8 个拟合对与 20 个 pending challenge 只支持教学诊断，搜索多个层/系数会带来选择偏差；结果不稳时补齐独立 family、修正 pair 或停用 steering。不能把推理期 steering 计作权重后训练覆盖。

## 32.7 复盘 CAA 的适用范围和本项目未验证边界

交代 CAA 论文在 Llama 2 7B/13B 上报告的范围，不把论文结果迁移至 Qwen2.5-0.5B 或客服风格。后续要先收集 tokenization、hook、资源和人审结果，再决定章纲是否拆分、增补 prompt/SFT 对照或改成失败案例。

## 32.8 实操交付：从运行产物形成可复核的诊断记录

说明小范围接口诊断与完整 sweep 的区别、默认层/系数组合下的生成规模，以及运行器拒绝复用非空输出目录的行为。组织 `run-manifest.json`、向量、generation ledger、盲审包、评分模板与独立条件 key 的交付关系；给出先盲审、后解盲、按样本与维度比较的操作顺序。规定报告运行命令、模型和环境版本、输入与代码哈希、资源、失败阶段及异常栈，区分静态交付、合成诊断和正式评估；未审核数据不得产生晋级结论。代码实现见 `projects-25-vertical-post-training/customer-support-workflow/scripts/run_caa_style_steering.py`，研究来源与适配边界见[CAA 实操依据](../../../research/book-25-vertical-post-training/book25-ch32-caa-steering-evidence-2026-12-11.md)。
