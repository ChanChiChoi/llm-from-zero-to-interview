# 第 62 章 EAGLE 与 EAGLE-3：附加候选头如何进入验证流程

## 中心思想与范围

本章比较独立 draft model 与 EAGLE 类附加候选路径，重点放在候选来源、target 验证、树状态、采样正确性和兼容性。论文能支持其发表时的方法与实验；当前运行时支持范围要查相应 release。

## 结构与知识范围

### 62.0 本章范围与证据

本章比较独立 draft model 与 EAGLE 类附加候选路径，重点放在候选来源、target 验证、树状态、采样正确性和兼容性。论文能支持其发表时的方法与实验；当前运行时支持范围要查相应 release。

### 62.1 推测解码的公共流程

推测路径可抽象为候选生成、target 验证、accepted prefix 提交和 rejected state 回收。候选来源可以是小型独立模型、target 的附加头或其他实现；不同来源的权重、调用成本、状态和兼容关系不同。

### 62.2 EAGLE 路线关注的对象

[EAGLE 论文](https://arxiv.org/abs/2306.08007)讨论利用 target 的 feature 信息生成 draft，并关注 feature uncertainty 与候选质量。相较独立 draft model，这类方法改变了候选的来源和需要绑定的内部接口：base model hidden、位置、候选头 artifact 与 runtime 必须对应。

### 62.3 EAGLE 与 EAGLE-3 的比较方法

阅读不同版本时，逐项核对：候选使用哪些表示、如何组织为序列或树、训练监督是什么、target 如何验证、支持哪些模型与 sampling、实验采用什么硬件和 workload。版本名本身不能证明候选长度、训练数据或 kernel 行为。

### 62.4 独立 draft 与附加 head 的系统取舍

哪个更快必须在相同 target、质量要求、硬件、batch 和输出分布下比较；参数量或接受率单项不足以得出结论。

### 62.5 候选线与树的验证

线性候选只有一个前进路径；树候选可以同时覆盖分支，但会增加节点、分支、position、grammar state 和临时 KV 的管理。target 选择可接受路径后，只将该路径的合法前缀推进到正式 cache。

### 62.6 Greedy 与随机采样

Greedy 推理可以按 target 的选择验证候选。随机采样要说明使用的 speculative sampling 规则，以及它是否保持 target 的输出分布。

### 62.7 临时状态与提交规则

候选树的 KV/page、feature buffer、grammar state 和 stream delta 都属于临时状态。target 选定路径后，accepted prefix 才能原子提交；其余分支要释放。

### 62.8 版本 manifest

适配记录至少包括 target revision、head revision、tokenizer/template、hidden schema、position、dtype/quantization、并行布局、engine ABI、sampling 与 grammar 支持范围。记录固定 prefix 的候选回放结果和模块 checksum。

### 62.9 性能与工作负载评估

与 target-only baseline 同条件测试代码、JSON、普通文本、工具调用、不同上下文长度和并发。记录 acceptance 分布、候选/验证时间、target calls、临时显存、TTFT、TPOT、p99、输出质量与 fallback。

### 62.10 失败场景与回退

故障回放覆盖 artifact 错配、候选全部拒绝、树部分匹配、grammar 失败、target 超时、取消、临时 page 泄漏和 worker 故障。检查正式 KV、可见 stream、usage、stop reason 与工具动作。

### 62.11 面试回答与练习

回答“EAGLE 和独立 draft 有什么区别”时，从候选来源和绑定关系说起，再讲 target verification、资源成本、回滚契约与适用条件。不要仅用“一个更快”作为结论。

### 62.12 本章小结

EAGLE 类路径改变的是候选生成方式，target 仍掌握最终提交。附加表示可能减少某些 draft 成本，也会增加与 target、hidden schema 和 runtime 的绑定。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-speculation-and-protocol-evidence-2026-12-02.md)。
