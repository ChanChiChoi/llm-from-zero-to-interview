# 第三册联网核查与正文复核记录（2026-12-24）

## 范围与方法

本轮按用户要求处理第三册《大模型算法岗实战手册》：先读简介/目录/设计大纲，联网核对 2025—2026 的工具与工程进展，再看总纲、目录、18 章中心思想、32 个正文文件的正文与面试题；对不合理的章节层级、编号和过薄小节做结构调整与扩写。检索日期 2026-12-24，下列来源经搜索页面/摘要核对，未做全文逐页精读或独立运行复现。

## 联网发现与正文落点

### 1. PyTorch、Hugging Face、TRL 与 PEFT

- **PyTorch 2.12 发布说明**：公开介绍 torch.accelerator.Graph 统一图捕获/重放、torch.export.save 对 Microscaling（MX）量化格式的支持、fused Adagrad、CUDA batched eigh 加速等；2.10 发布说明还提到 torch.compile 支持 Python 3.14、DebugMode 数值调试、varlen_attn 等。本册已有代码验证记录绑定 PyTorch 2.12.0+cpu、文档按 2.15 核对；本轮没有发现需要改写数学机制的变化，正文保留原版本标注，不把新 API 写进教学代码的必需路径。
  - 来源：https://pytorch.com.tw/blog/pytorch-2-12-release-blog ；https://pytorch.ac.cn/blog/pytorch-2-10-release-blog
- **TRL Chat Templates 与 assistant_only_loss**：TRL 文档说明 assistant_only_loss=True 需要对话模板包含 {% generation %}/{% endgeneration %} 标记来生成 assistant mask；TRL 为 Qwen、Llama、DeepSeek-V3、GPT-OSS 等维护了修补后的模板并在受支持模型中适配，自定义模板仍需检查。TRL v1.20.0 的 DPOTrainer 文档仍接受带显式 prompt 或隐式 prompt 的标准/对话格式偏好样本。正文第 4 章 4.2.4 补充了 2026-12 复核说明，提醒检查 mask 覆盖率/模板版本。
  - 来源：https://huggingface.co/docs/trl/chat_templates ；https://huggingface.co/docs/trl/v1.20.0/zh/dpo_trainer
- **PEFT LoRA 文档**：确认 LoraConfig 的 r、lora_alpha、target_modules、lora_dropout、bias、modules_to_save 等基础参数；正文第 4 章已按目标版本文档展开，未加入未经验证的“最优 target_modules”清单。

### 2. vLLM 调度、前缀缓存与量化/推测解码

- **vLLM Automatic Prefix Caching**：公开文档说明 APC 按 block 内容与前缀哈希缓存 KV，enable_prefix_caching=True 开启；命中共享前缀可跳过对应 prefill 计算，但不减少 decode 新 token 的生成时间，也不在无共享前缀/生成占主导时带来提升。正文第 6 章 6.3.4 后补充了 APC 的命中条件、收益边界和与语义记忆的区别。
  - 来源：https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
- **vLLM V1 调度与抢占**：公开文档镜像说明 V1 在多数情况下默认启用 chunked prefill、调度上优先 decode；KV 不足时默认抢占模式为 RECOMPUTE（而非 SWAP），会重算并在日志/指标中留下抢占计数；gpu_memory_utilization、max_num_seqs、max_num_batched_tokens 可用于资源调节，但各有吞吐/延迟/显存代价。正文第 6 章据此补充了排查顺序，并注明参数/默认值须按实际部署版本文档核对。
  - 来源：https://vllm.ooos.top/configuration/optimization （社区镜像，非一手仓库；已按“需核对目标版本”处理）
- **推测解码/assisted generation**：正文已有 Transformers 与推测解码的版本边界；本轮未新增未经验证的加速倍数，继续强调接受率、draft 成本、验证开销、额外显存与 batch 条件，以及 greedy 验证与采样分布校正的区别。

### 3. RAG 切分与索引

- **Anthropic Contextual Retrieval**：该工程博客（2024-09）提出在索引前用 LLM 为每个 chunk 生成约 50—100 token 的上下文说明，再参与 embedding 和 BM25，并配合 rerank；优点是把切块丢失的上下文补回，代价是索引阶段 LLM 调用、额外 token、说明质量与版本管理。正文第 7 章 7.1.3 补充机制、成本与评估边界，未写入二手摘要中的具体失败率数字。
  - 来源：https://www.anthropic.com/news/contextual-retrieval
- **Late Chunking**（arXiv:2409.04701）：先用长上下文 embedding 模型编码整篇文档，再对 token 级表示按 chunk 池化，使 chunk 向量保留全文上下文；受 embedding 模型窗口、文档结构和池化规则限制。正文与 Contextual Retrieval 并列说明，不把它写成通用替代方案。
  - 来源：https://arxiv.org/abs/2409.04701

### 4. 工具协议与 Agent 安全

- **Model Context Protocol（MCP）基础协议 2026-07-28**：规定 JSON-RPC 2.0 的请求/响应/通知、生命周期/能力协商/版本兼容；服务器可公开 tools/resources/prompts，客户端可提供 sampling/roots 等能力；基础协议与版本控制是必须支持的组件。**授权规范**：HTTP 传输的授权基于 OAuth 2.1 子集、受保护资源元数据与授权服务器发现（RFC 6750/8414/7591/8707/9728/9207、OpenID 等）；授权对支持 HTTP 的实现应按规范执行，stdio 实现不应遵循 HTTP 授权而从环境取凭据；核心授权并非所有传输都强制，动态客户端注册已弃用但保留兼容说明。
  - 来源：https://modelcontextprotocol.com.cn/specification/2026-07-28/basic/index ；https://modelcontextprotocol.com.cn/specification/latest/basic/authorization
- 正文第 8 章新增 8.1.7 节，把 MCP 放回“发现/调用协议”的位置，强调协议不替代业务授权、语义校验、沙箱、注入防护与审计；并对照 OpenAI Function Calling 的 strict/schema/工具调用上限，说明严格 schema 也不替代服务端授权。
  - 来源：https://developers.openai.com/zh-Hant/api/docs/guides/function-calling?api-mode=chat
- 2026 年 LLM-as-judge 跨领域比较研究（5 个 LLM judge 与 6 位临床医生、11 项标准、英语/基尼亚卢旺达语）提示 judge 只在少数标准匹配人类且跨语言性能/成本下降；本册第 9 章已有人工评测/judge 偏差与校准讨论，本轮未把该研究的具体数字写入正文，仅作为“judge 不能代替人工/证据”的外围支持。
  - 来源：https://pubmed.ncbi.nlm.nih.gov/42477479/

### 5. 多模态与语音接口

- **Qwen3-VL**：官方博客（2025-09）介绍 Qwen3-VL-235B-A22B（Instruct/Thinking）、早期文本/视觉混合预训练、2D/3D grounding 相对坐标、GUI/Agent、256K 原生上下文可扩至 1M、视频时间戳等。正文第 11 章 11.3.3 补充版本观察，说明 Qwen2.5-VL 示例可回查但更换 Qwen3-VL 需重新核对 processor/模板/grid/接口，不把厂商榜单外推为本地任务效果。
  - 来源：https://qwen.ai/blog?id=qwen3-vl
- **Whisper large-v3-turbo 与 faster-whisper**：OpenAI Whisper 仓库提交引入了 large-v3-turbo 模型（具体结构/参数以 commit 和模型卡为准）；faster-whisper README 说明其用 CTranslate2 重新实现 Whisper，公开报告在相同准确率下可至多约 4 倍加速、占用更少内存并支持 8-bit 量化。正文第 13 章 13.1.3 补充两者边界：部署引擎的转换、量化、VAD、时间戳、批次/依赖版本需单独验证，且不能把“更快”写成“同等质量便宜 4 倍”。
  - 来源：https://github.com/openai/whisper ；https://github.com/SYSTRAN/faster-whisper

## 本轮结构/正文复核与修改决定

1. **总纲**：原设计目录缺失总纲；新建 总纲.md，明确书册定位、18 章/32 文件的内容版图、每部分写作与 6 道面试题要求、知识主线、跨册分工和资料基础。
2. **目录与层级**：保留 18 主题章与 32 个连续文件（不拆并主题），统一长文件 H1 的“上/中/下”与“一/二/三/四”标记；删除正文中突兀的 4.2（续）/4.6（续）二级标题，让 4.2.7—4.2.9、4.6.8—4.6.12 回到对应小节；把第 10 章“实验运行后”从无编号二级标题独立为 10.3，并把原 10.2.7—10.2.12 重编号为 10.3.1—10.3.6；同步更新设计大纲与目录说明。
3. **小节编号**：全书 32 个文件的 H3 统一为“章.节.小节”连续编号；原先第 5、7、9、10、15—18 章的未编号 H3 全部纳入序列，530 个编号 H3 校验连续、无重复；原 H4 保留为更细步骤（39 个）。
4. **正文问题与加厚**：第 10 章 10.1 轨迹内容原本集中在大段正文而只有一个“资料与证据边界”小节，保留其完整叙述不硬拆；补厚了 2.6.1、9.3.3 四个事实性层次、9.5.4 路线二/五、9.6.4 标注四步、10.2.3 四种随机化单元、10.2.8 输出随机性/多轮/成本/低频事件、18.1.3/4/6/7（LoRA/DPO/RAG/Mamba）等过薄叶节点。
5. **新增内容落点**：第 4 章 TRL 模板/mask 复核、第 6 章 vLLM APC/调度、第 7 章 Contextual Retrieval/Late Chunking、第 8 章 MCP、第 11 章 Qwen3-VL、第 13 章 faster-whisper/turbo；正文明确区分版本、实现方数字与教学/本地结果。
6. **面试题**：32 个正文文件末尾各新增“## 本部分面试题”6 题（合计 192 题），每题含回答要点；题目按文件主题覆盖机制、shape/数值、故障定位、实验/取舍与边界。

## 边界与未验证

- 未运行正文代码/项目（含纯 Python 与 Hugging Face/vLLM 片段）；代码状态仍按原文“静态审阅/未运行”或“已验证”的原始标记，不把本轮结构检查当运行验证。
- 未在 GitHub 或 PDF 渲染环境验证公式/表格/Mermaid；未重建第三册 PDF；未执行 pandoc 渲染。
- 未全量在线复核既有外链；新增/修改处来源见上，部分为社区镜像或二次介绍，已标注需按目标版本/一手文档核对。
- 2026 末 PyTorch/Transformers/vLLM 等版本迭代快；正文保留旧验证记录与版本边界，部署时应重新核对 API、默认行为、硬件支持与模型卡。
- 2026 年 LLM-as-judge 跨领域研究未写入正文，仅作研究记录；后续若在第 9 章扩展跨语言/医疗评测时再补。
