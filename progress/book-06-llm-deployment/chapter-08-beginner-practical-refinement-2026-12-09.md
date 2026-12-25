# 第六册第 8 章《并行推理与多 GPU 服务》精修记录（2026-12-09）

## 本轮范围与判断

本轮按既有章节中心思想处理多 GPU 部署决策链。章节以 8 卡 70B 服务为贯穿问题，正文覆盖权重与 KV 容量、TP/PP/EP、多副本与路由、跨卡通信、状态所有权、故障恢复和 Prefill/Decode 解耦。检查讲解方式后保留现有标题和主体顺序；主要理解断点集中在 §13：一个 toy demo 同时计算显存、collective payload、PP activation 和人为路由分数，读者要在多个目标间切换，前文已用手算讲过的项目又重复了一遍。

## 正文修改

- §13 收敛为“8×80 GiB 上三个候选布局是否放得下”的账本，只保留权重、24 条同长活动请求的 KV、每卡运行预留、卡数检查和活动序列 toy 容量。
- 明确列出教学假设、单请求 KV 的手算入口、三个布局的中间量与结果，并区分显存筛选、并发容量、服务吞吐和上线实测。
- 移除本 demo 中超出该问题范围的 TP/PP 逻辑通信 payload 与人为路由分数；这些概念仍由对应正文段落和 §14 部署案例承担。
- §12.1 增加 SGLang Decode KV allocation policy 的工程例子：提前预留和等 Prefill 完成后再预留，会分别改变 Decode 槽位占用、Prefill 侧 KV 保留及 chunked prefill/传输重叠。
- 标题、层级和章内导航未变；代码标注“静态审阅，未运行”。

## 研究与校验

- 当前 vLLM 官方文档确认 P/D 解耦仍为 experimental、功能本身不提升吞吐，NixlConnector 提供 fully async send/recv 示例；SGLang 官方当前文档说明默认 KV 预留时机和 `prefill_complete` 取舍。来源及边界见 `research/book-06-llm-deployment/book-06-multi-gpu-deployment-2026-12-09.md`。
- `git diff --check -- book-06-llm-deployment/chapters/08-并行推理与多gpu服务.md` 通过。
- 相比 Git HEAD，40 个 Markdown 标题全部保持一致；58 个代码围栏标记成对；本章相对链接静态检查未发现缺失目标。
- 没有运行示例代码、测试或构建。算例按所列结构和均匀分片假设手算；公式渲染未做平台级视觉复核。实际 rank 显存、通信开销、负载性能、SGLang 版本与配置兼容仍需目标环境验证。

## 交接

第 8 章本轮聚焦改写已落在原正文。按用户持续目标继续检查第六册后续章节，再按书系顺序推进后续各册；本条只记录本轮交付，不据既有 progress 状态判断后续章节是否可跳过。
