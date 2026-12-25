# 第六册部署与推理工程：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第六册本轮全书精修核对 2026 年末推理服务生态、低精度 KV 与 GPT-6.2 Astra 公开合同；下列内容按来源类型和证据边界分层。动态文档、供应商自报数字和二手转载不能替代目标系统实测。

## 1. 引擎生态与版本状态（公开页面/二手比较）

- 公开对比文章（2026-11-14 访问）列出：vLLM 最新稳定版 v0.32.0（2026-10-18，v0.33.0 在 RC）、SGLang v0.5.23（2026-11-02）、TensorRT-LLM v1.2.1（2026-04-20）与 v1.4.0rc3（2026-11-06）；并指出 TensorRT-LLM 1.2 移除 TensorRT backend、PyTorch 成为唯一执行 backend。该文的版本日期和表格是二手汇总，第六册正文沿用官方迁移页/当前文档核对后的表述，未把二手排名写入正文。来源：https://metarix.io/vllm-vs-sglang-vs-tensorrt-llm （访问于 2026-12-24）。
- 公开基准文章（2026-11-13 更新）称 Hugging Face 于 2025-12 将 TGI 转入维护模式、2026-03-21 归档仓库；其自身 benchmark 仅覆盖特定模型/GPU/版本且原始数据未公开。第六册第 5 章已用官方 TGI 文档说明 maintenance mode，不引用该文的排名。来源：https://www.rightnowai.co/zh/blog/vllm-vs-sglang-vs-tensorrt-llm-benchmark （访问于 2026-12-24）。
- 该比较还列出公开特性：vLLM 的 OpenAI-compatible/Anthropic Messages/gRPC、PagedAttention、continuous batching、chunked prefill、prefix caching、推测解码（n-gram/suffix/EAGLE/DFlash）、P/D 与 KV connectors（NIXL/Mooncake/LMCache/CPU offload）；SGLang 的 RadixAttention、HiCache、结构化输出（XGrammar 等）、P/D 与推测解码；TensorRT-LLM 的 NVIDIA kernel/FP4/FP8/NVFP4 KV 支持。特性列表不是性能或兼容性承诺，正文仍要求目标版本/模型/硬件回放。

## 2. P/D 分离与上下文并行（vLLM/SGLang 官方博客/文档，发布方自报）

- vLLM 中文博客《从 Day 0 到生产 SLA:使用 vLLM 在 24 个 NVIDIA B300 GPU 上提供 GLM-5.2 服务》（2026-07-23）报告 3×8 GPU B300、4 Prefill + 1 Decode、GLM-5.2-NVFP4、NIXL 传输：随机数据集峰值总吞吐约 162,207 tok/s，256K 输入时约 57,660 tok/s，平均 TPOT 约 16.6—19.2 ms；目标为平均 TTFT ≤ 2.5 s、平均 TPOT ≤ 20 ms。作者称 P/D 交接后首个 decode step 只有 1 token，而开启 MTP 的在途请求每步可能 1+N token，混合形状会退到分段/eager 路径；并提到 MTP 与 P/D 交接时需等待远程 KV 传输完成再分配投机 token 槽位，避免最终 partial KV block 错误；相关修复进入 v0.25.0+。这是发布方在特定模型/硬件/负载下的自报结果，不能外推为通用 SLA。来源：https://vllm.com.cn/blog/2026-07-23-glm-5.2-nvfp4-b300-pd （访问于 2026-12-24）。
- vLLM 文档的 context parallel deployment 说明：prefill context parallel 把长请求切块给多 GPU；decode context parallel 沿序列维切 KV 以消除 TP 过大时的 KV 冗余复制（例如 MLA 只有 1 个 KV head 时 TP8 会复制 2 倍，可加 -dcp 2）；具体支持绑定版本。来源：https://docs.vllm.com.cn/en/latest/serving/context_parallel_deployment （访问于 2026-12-24）。
- llm-d 文档指出集群级问题：单副本内 prefix cache 无法避免跨副本轮询导致的命中率下降；llm-d 提供前缀感知路由、全局 KV 索引/分层卸载、P/D、宽专家并行与 SLO 感知流控；文中报告特定配置（Llama 3.1 70B、AMD MI300X）相对轮询 3× 输出吞吐与 2× 更快 TTFT，属于厂商/项目自报基准。来源：https://docs.vllm.com.cn/en/latest/deployment/integrations/llm-d 与 SGLang llm-d 文档 https://docs.sglang.com.cn/docs/advanced_features/llm-d （访问于 2026-12-24）。

## 3. NVFP4 KV Cache 实验进展（二手转载，待独立复现）

- LMSYS Org 一篇关于 SGLang NVFP4 KV 的文章（经 xhh.club 中文转载摘要，访问于 2026-12-24）称：NVFP4 用 E2M1 4-bit 值、每 16 值一个 FP8 block scale 再加 per-tensor FP32 global scale，存储约占 FP8 的 56%；decode 在核内即时反量化，等并发 decode 吞吐提升约 26—30%，等容量 32K/160K/1M 并发约从 44/10/1 增至 70/15/2，decode 吞吐提升约 37—78%；prefill 基本无增益、等并发 TTFT 约增 0.20—0.40%；Qwen3.8-27B 在 GPQA-Diamond 与 SWE-bench Verified 上约低 1 个百分点；支持仍为实验性，涉及 SM100/103/12x、GQA/Sparse MLA，1M 上下文测试超出模型原生 262,144。原文未获得，以上为二手摘要且无独立复现，正文按“候选线索”写入第 16 章，不作为通用性能承诺。来源：https://xhh.club/e/wMLhUIuzwaipYibruv51n 。
- NVIDIA 开发者论坛帖（2026-07-19）在 RTX PRO 6000 Blackwell / DGX Spark 上用 Qwen3-4B、SGLang 比较 NVFP4 与 FP8 KV，报告 KV token 容量约 1.68—1.69 倍；属于用户/论坛测量，未给出完整质量与复现包。可用于观察“容量收益与模型/硬件配置强绑定”，不写成通用数字。来源：https://forums.developer.nvidia.com/t/nvfp4-vs-fp8-kv-cache-on-rtx-pro-6000-blackwell-and-dgx-spark/377425/1 。

## 4. GPT-6.2 Astra 官方 API 合同（官方文档，2026-12-24 复核）

- 模型页（https://developers.openai.com/api/docs/models/gpt-6.2-astra ，2026-12-24 访问）显示：上下文窗口 1,050,000；最大输入 922,000；最大输出 128,000；知识截止 2026-05-18；文本+图片输入、文本输出，不支持音频/视频；价格 $8/M 输入、$40/M 输出；缓存读取 $0.40/M、缓存写入 $10/M（30 分钟）或 $20/M（12 小时，Standard 短上下文）；输入超过 272K 后整次请求输入/缓存费率 ×2、输出 ×1.5；Batch 为 Standard 的 50%，Fast 为 2×；Ultrafast 截至 2027-02-28 为 3×，2027-03-01 起 6×；后台完成窗口 2 小时/8 小时有折扣；reasoning effort 设为 none 会被拒绝；Responses API 支持多智能体（公开 beta）和工具搜索等工具清单。
- 该页及定价/指南为动态文档；价格、折扣资格、endpoint、模型可用区和多智能体覆盖需在实际上线账户再核对。第六册第 18 章只把这些作为有日期的受管 API 合同案例，不推断模型内部结构或本地 runtime。
