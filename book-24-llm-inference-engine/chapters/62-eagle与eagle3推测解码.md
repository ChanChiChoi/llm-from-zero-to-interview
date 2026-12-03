# 第 62 章 EAGLE 与 EAGLE-3：附加候选头如何进入验证流程

## 62.0 本章范围与证据

本章比较独立 draft model 与 EAGLE 类附加候选路径，重点放在候选来源、target 验证、树状态、采样正确性和兼容性。论文能支持其发表时的方法与实验；当前运行时支持范围要查相应 release。

本章引用 [EAGLE](https://arxiv.org/abs/2306.08007)、[EAGLE-3](https://arxiv.org/abs/2503.01840) 论文和 [vLLM speculative decoding 文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)；文中不将论文 speedup 外推为生产保证。

## 62.1 推测解码的公共流程

推测路径可抽象为候选生成、target 验证、accepted prefix 提交和 rejected state 回收。候选来源可以是小型独立模型、target 的附加头或其他实现；不同来源的权重、调用成本、状态和兼容关系不同。

target 仍负责最终确认。候选头越贴近 target hidden 并不意味着可以略过验证，也不自动保证随机采样分布等价。

## 62.2 EAGLE 路线关注的对象

[EAGLE 论文](https://arxiv.org/abs/2306.08007)讨论利用 target 的 feature 信息生成 draft，并关注 feature uncertainty 与候选质量。相较独立 draft model，这类方法改变了候选的来源和需要绑定的内部接口：base model hidden、位置、候选头 artifact 与 runtime 必须对应。

论文中的具体 feature、训练法和实验设置只适用于论文说明的版本。不要把 EAGLE、EAGLE-2、EAGLE-3 的所有机制合并成一个未经限定的“EAGLE 算法”。

## 62.3 EAGLE 与 EAGLE-3 的比较方法

阅读不同版本时，逐项核对：候选使用哪些表示、如何组织为序列或树、训练监督是什么、target 如何验证、支持哪些模型与 sampling、实验采用什么硬件和 workload。版本名本身不能证明候选长度、训练数据或 kernel 行为。

[EAGLE-3 论文](https://arxiv.org/abs/2503.01840)提供该方法的公开研究证据；引用论文结果时，应同时给出 target model、batch、输出分布和评估任务范围。换量化、模板、grammar 或高并发设置后需要重新测量。

## 62.4 独立 draft 与附加 head 的系统取舍

| 维度 | 独立 draft model | 附加候选 head |
| --- | --- | --- |
| 候选来源 | 独立模型前向 | target hidden/feature 上的附加模块 |
| 资源 | 额外权重、cache 与运行调度 | 附加 artifact、hidden 接口和临时状态 |
| 升级 | 可单独更换，但 tokenizer/分布要匹配 | 更紧密绑定 base revision 和 runtime |
| 主要风险 | draft/target 分布差异 | hidden/layout/ABI 与 head 不匹配 |

哪个更快必须在相同 target、质量要求、硬件、batch 和输出分布下比较；参数量或接受率单项不足以得出结论。

## 62.5 候选线与树的验证

线性候选只有一个前进路径；树候选可以同时覆盖分支，但会增加节点、分支、position、grammar state 和临时 KV 的管理。target 选择可接受路径后，只将该路径的合法前缀推进到正式 cache。

每个临时节点应关联 request、parent position、token、verification status 和可回收资源。候选树的宽度和深度受验证成本、显存和 scheduler 预算约束，不是越大越好。

## 62.6 Greedy 与随机采样

Greedy 推理可以按 target 的选择验证候选。随机采样要说明使用的 speculative sampling 规则，以及它是否保持 target 的输出分布。若引擎采用近似或有偏模式，性能报告必须显式说明，不应称作“无损加速”。

正确性检查要覆盖 temperature、top-p、重复惩罚、stop token 和 grammar。高 acceptance 只说明候选常被采用，不证明最终分布未改变。

## 62.7 临时状态与提交规则

候选树的 KV/page、feature buffer、grammar state 和 stream delta 都属于临时状态。target 选定路径后，accepted prefix 才能原子提交；其余分支要释放。取消、抢占、OOM 或 worker 重启时，系统从最近 committed state 恢复。

外部工具调用必须晚于 target 确认、结构化解析和宿主权限判断。候选树中出现合法 JSON 不构成执行授权。

## 62.8 版本 manifest

适配记录至少包括 target revision、head revision、tokenizer/template、hidden schema、position、dtype/quantization、并行布局、engine ABI、sampling 与 grammar 支持范围。记录固定 prefix 的候选回放结果和模块 checksum。

权重成功加载只说明文件与部分结构可读；上线前仍需验证 token 序列、拒绝回滚、缓存、stream 和目标 GPU 上的资源行为。具体字段依实现调整。

## 62.9 性能与工作负载评估

与 target-only baseline 同条件测试代码、JSON、普通文本、工具调用、不同上下文长度和并发。记录 acceptance 分布、候选/验证时间、target calls、临时显存、TTFT、TPOT、p99、输出质量与 fallback。

若接受率提高但候选生成、树验证或临时 KV 增加了排队和抢占，端到端服务仍可能变慢。论文结果和模型卡结果应标明数据来源与硬件条件。

## 62.10 失败场景与回退

故障回放覆盖 artifact 错配、候选全部拒绝、树部分匹配、grammar 失败、target 超时、取消、临时 page 泄漏和 worker 故障。检查正式 KV、可见 stream、usage、stop reason 与工具动作。

出现协议错误、cache 污染或 artifact 不兼容时关闭候选路径；回退保留正式前缀并释放临时树状态。关闭原因应进入 trace，避免把低接受率隐藏在聚合均值中。

## 62.11 面试回答与练习

回答“EAGLE 和独立 draft 有什么区别”时，从候选来源和绑定关系说起，再讲 target verification、资源成本、回滚契约与适用条件。不要仅用“一个更快”作为结论。

练习：设计附加 head manifest；构造第二层拒绝的树回放；比较论文指标和本地目标 workload 的分母与限制。

## 62.12 本章小结

EAGLE 类路径改变的是候选生成方式，target 仍掌握最终提交。附加表示可能减少某些 draft 成本，也会增加与 target、hidden schema 和 runtime 的绑定。接受率、采样正确性、cache 回滚和同条件端到端测量共同决定其价值。
