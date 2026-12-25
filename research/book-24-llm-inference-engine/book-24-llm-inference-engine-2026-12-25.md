# 第二十四册 推理框架与 Serving Engine：2026-12-25 联网复核记录

复核日期：2026-12-25。用途：在前序 2026-12-01 至 12-09 逐章精修与证据记录基础上，复核 SGLang PD 分离公开文档与现有 2026 推测解码/服务证据边界。本轮未运行框架/GPU/KV/基准，未逐条打开全部官方页面。

## 1. SGLang PD 分离文档（2026-12-25 访问）

- 访问 SGLang 文档 PD 分离页（http://docs.sglang.com.cn/advanced_features/pd_disaggregation.html 与 https://docs.sglang.com.cn/docs/advanced_features/pd_disaggregation）：说明 prefill 计算密集、decode 内存/KV 密集，混跑批调度效率问题；传输后端可用 --disaggregation-transfer-backend 选择 mooncake（文档称默认）、mooncake_tcp、nixl、mori 或 ascend（可用性依版本/硬件/部署）。
- 解码 KV 分配策略：默认 early 会在 prefill 完成前预留目标 KV 槽，长 prefill 可能占用槽而 decode 等待；prefill_complete 在 prefill 完成并发出就绪后由 decode 预留槽并启动传输握手。文档明确该选项不是通用吞吐提升，且有传输后端/并行/流水线/缓存/推测/角色切换等不支持配置；需两端一致升级、旧 decode 可能不强制布局检查，并在版本不匹配/不支持配置时拒绝验证。
- 文档还提到 decode 等待超时环境变量 SGLANG_DISAGGREGATION_WAITING_TIMEOUT 等操作细节。具体字段/默认/限制随版本变化，正文第 37 章 37.10 已作为版本化工程对照写入，不写成跨框架标准或性能承诺。

## 2. 既有 2026 研究与版本边界（保留）

- research 目录已有 book24-generate-to-engine-2026-12-01.md、book24-continuous-batching-evidence-2026-12-08/09.md、book24-kv-block-manager-evidence-2026-12-08.md、book24-eagle-eagle3-evidence-2026-12-09.md、book24-dspark-serving-evidence-2026-12-09.md、book24-acceptance-length-metrics-evidence-2026-12-09.md、book24-capacity-cost-slo-drill-evidence-2026-12-09.md 等记录，覆盖 vLLM/SGLang 机制、PagedAttention/连续批、PD/KV 迁移、MTP/EAGLE/NEXTN/DSpark、benchmark/部署/容量等。
- 这些记录中的模型/框架/参数/基准/论文/版本数字只支持各自公开设置与日期；本轮未独立复现，未把新版本默认/厂商性能/论文加速写成通用保证。

## 3. 使用边界

- 推理框架/内核/硬件/模型/量化/推测解码与 PD 实现更新快；正文按目标版本/模型/硬件/负载/配置理解，教学实现不直接当生产 service；参数调优/接受长度/容量/成本需压测/灰度/回滚。
- 本轮只做结构/文本/链接/围栏/控制字符/git 空白检查与文档摘要级联网复核；未运行 vLLM/SGLang/模型/基准，未构建 PDF，未做公式/表格/Mermaid 目标平台渲染，未打开全部外链。
