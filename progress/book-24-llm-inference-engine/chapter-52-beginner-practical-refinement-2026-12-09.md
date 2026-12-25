# 第五十二章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：持续落实从第六册开始向后精修的书系目标：让小白读者能沿真实请求路径理解系统，读后能与资深项目工程师面试官讨论机制、设计理由、失败处理和工程取舍；采用平铺直叙和实战讲解，不以公式开场。
- 范围：仅直接替换第二十四册第五十二章正文，保留既定章节锚点；本轮未使用旧 progress 状态决定精修范围。

## 诊断与写作决定

旧稿覆盖 scheduler、token 与 block budget、prefix lookup、chunked prefill、preemption、BatchBuilder 和 OutputProcessor，但主要内容较快进入调度流程与状态字段，读者不容易先建立完整请求路径；对“已计划 token、已写入 KV 的 token、已采样输出 token”的提交边界也需要更明确。

正文按“请求进入—前缀复用—选择本轮工作—预留 blocks—构造 batch—执行—提交结果—清理或恢复”展开。采用 block size 为 4 的小型请求轨迹组合说明两个预算、缓存命中、chunk 位置和 pending decode token；以状态表、请求位置追踪、失败阶段表、调度日志字段及负载场景讲清各组件接口。

将 num_computed_tokens 明确定义为教学口径中的连续有效 KV 前缀长度。forward 成功才推进计算进度；新采样输出单独进入输出历史，等下轮作为输入处理后才写入其 KV。明确 scheduler 的职责顺序、抢占策略、缓存回收和指标名称均有 runtime/version 边界；不把教学顺序或抽象接口说成所有框架的固定实现。

## 研究与证据

- 本轮来源、版本、支持范围和未验证项：[研究记录](../../research/book-24-llm-inference-engine/book24-scheduler-kv-prefix-preemption-evidence-2026-12-09.md)。
- 复核了当前 vLLM V1 架构和调优文档，使用 Orca 论文说明 iteration-level scheduling 的动机，并参考 vLLM 工程文章和 v0.32.0 课程轨迹讲解调度与 block 行为。
- 没有运行 serving engine、GPU forward 或压力实验；延迟、吞吐、抢占成本及缓存收益未在本地验证。

## 修改与校验

- 直接替换 book-24-llm-inference-engine/chapters/52-把调度kv-cache-prefix-cache和preemption串起来.md。
- 正文与已确认章节大纲的 52.0–52.30 锚点逐项一致（31/31）；研究记录本地链接存在；tilde 代码围栏成对；无行尾空格；git diff --check 通过。
- 未运行自动化测试或 PDF 构建。伪代码用于解释调度职责和提交边界，不表示在项目环境执行验证通过。
- 没有改动本册目录、章节大纲或其他配套资料。

## 后续

继续按章节顺序精修第五十三章及之后内容；本记录只确认第五十二章正文修改，不代表本册或后续书册完成。
