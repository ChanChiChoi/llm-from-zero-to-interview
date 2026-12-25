# 第 62 章：EAGLE 与 EAGLE-3：附加候选头如何进入验证流程

## 62.0 本章范围与证据

推测解码分两边：draft（候选模块）先提出后续 token，target model（负责正式输出的目标模型）再核验。本章重点看 EAGLE 怎样利用 target 的中间表示来做 draft，EAGLE-2 怎样按当前上下文调整候选树，EAGLE-3 又怎样改变 draft 的训练和输入。

EAGLE 不是“给 target 随便加几个预测头”就能工作的通用插件。它有与 target 配套的候选模块，并依赖 target 暴露的特征和推理引擎实现。本文沿同一棵候选树讲完整流程；论文用于解释方法，当前运行能力要按固定 release 和 checkpoint 核对。

本章依据 EAGLE、EAGLE-2、EAGLE-3 论文，以及 vLLM 当前文档和工程测量。旧稿引用的 arXiv 2306.08007 指向另一篇论文；正确的 EAGLE 原论文入口是 [ICML 2024 论文页](https://proceedings.mlr.press/v235/li24bt.html)。其他来源和适用边界见[本章研究记录](../../research/book-24-llm-inference-engine/book24-eagle-eagle3-evidence-2026-12-09.md)。

## 62.1 推测解码的公共流程

先回想普通 decode：target 每次给出下一个 token，服务端把它加进上下文，再让 target 计算下一步。推测解码把中间动作改为“先提出一组可选后续，再让 target 一起核验”。

整轮可以读成：

**已提交上下文 → draft 生成候选线或候选树 → target 按候选结构核验 → 选定可接受路径 → 提交该路径的确认前缀 → 回收其他分支**

不同方法主要在 draft 阶段有差异：独立 draft model 会额外运行一个小模型；EAGLE 类方法使用与 target 配套的小候选模块，并读取 target 的中间特征。无论候选从哪里来，target 的核验和正式提交都不能省略。

## 62.2 EAGLE 路线关注的对象

模型处理文本时，不只输出 token 的概率；经过每层网络后，它还会产生供后续层使用的中间表示，称为 feature 或 hidden state。EAGLE 原论文取 target 的倒数第二层表示，也就是进入 LM head（把表示映射成下一个 token 概率的输出层）之前的信息。

EAGLE 的额外候选模块根据 target 已算出的 feature 预测后续 feature，再用 target 的 LM head 从预测 feature 得到候选 token。它还把已经采样出的 token 信息一并送回候选模块。

为什么要把 token 也送进去？同一个上下文下，下一个 token 可能有几种选择。假设 target 刚采样出“服务”，后续 feature 应该接在“服务”这条分支上；若采样结果是“缓存”，后续 feature 则属于另一条分支。只看前一段 feature，候选模块还不知道 target 实际走了哪条路。EAGLE 用已经产生的 token 来标明当前分支。

EAGLE 因此不只是“拿隐藏状态直接猜文本”：它的候选模块按 feature 和 token 继续生成 draft，target 再核验 token。原论文中的 embedding 与 LM head 复用 target 参数，但自回归候选模块仍需单独训练和加载；具体 checkpoint 怎样打包由实现决定。[EAGLE 原论文](https://proceedings.mlr.press/v235/li24bt.html)给出了候选模块和 feature/token 输入的细节。

## 62.3 EAGLE 与 EAGLE-3 的比较方法

这几个版本都保留 draft/verify 的大框架，变化集中在候选树和 draft 的输入、训练方式：

| 路线 | draft 主要看什么 | 怎样提出后续候选 | 变化解决什么问题 |
| --- | --- | --- | --- |
| EAGLE | target 的高层 feature，以及已采样的 token | 预测后续 feature，再通过 target 的 LM head 产生 token；可形成分支树 | 中间表示比只用 token 做草稿更有上下文信息；输入已采样 token 用来标明当前分支 |
| EAGLE-2 | EAGLE draft 的候选与置信度 | 按当前上下文扩展更有希望的树枝，并重新挑选要送去核验的节点 | 不再每次照搬同一棵固定大小的树 |
| EAGLE-3 | target 的低、中、高层表示和前一轮 draft 结果 | 直接预测 token；训练中模拟多步 draft，把候选模块自己的输出反馈给下一步 | 不再要求 draft 精确回归 target feature，并让训练过程见到更像在线推测的输入 |

EAGLE-2 不是另一套 target，也不是 EAGLE-3 的别名。它主要改变“当前这次要把树扩到哪里”。EAGLE-3 则改变 draft 如何表示 target 信息、怎样训练多步候选；论文说明它仍可配合 EAGLE-2 的树形候选技术。[EAGLE-2 论文](https://arxiv.org/abs/2406.16858)和 [EAGLE-3 论文](https://arxiv.org/abs/2503.01840)分别限定了这些改动。

记版本时可以问三个问题：draft 的输入是什么？它预测 feature 还是 token？这次候选树是固定形状还是按上下文调整？这比只背版本号更能回答工程追问。

## 62.4 独立 draft 与附加 head 的系统取舍

| 对比项 | 独立 draft model | EAGLE 类候选模块 |
| --- | --- | --- |
| 候选怎么来 | 额外运行一个规模较小的语言模型 | 读取 target 中间表示，再由配套模块产生候选 |
| 额外资源 | draft 权重、前向计算、通常还有 draft 状态与调度 | 候选模块权重和计算，以及 feature、树节点和临时状态 |
| 绑定关系 | 两模型需对齐 tokenizer、token ID 和采样接口 | 还需匹配 target revision、feature 层与形状、位置和引擎接线 |
| 更换与维护 | 可以单独换 draft，但要重新确认和 target 的匹配 | 和 target 内部表示耦合更紧，target 升级时通常要重新验收 |

附加模块不一定比独立 draft 快。它可能省去一部分完整 draft model 的计算，却引入 feature 传递、分支核验和树状态管理。要比较两条路线，固定 target、请求、硬件、并发和采样设置，然后比较 draft/verify 时间、目标服务指标和显存；参数量或接受率单项不能替代这次测量。

## 62.5 候选线与树的验证

线性 draft 只有一条路；树 draft 会把不确定的后续分开试走。用发布状态说明来走查一轮。假设已提交前缀是“发布切回后，当前状态为”，draft 树给出三条教学用分支：

~~~text
前缀
├─ 服务
│  ├─ 已 → 恢复
│  └─ 仍 → 不可用
└─ 缓存
   └─ 未 → 刷新
~~~

这些中文片段只是帮助读者看懂分支，不能据此推断 tokenizer 如何切分。target 核验树时，会计算每个候选位置的概率；树 attention mask 要让节点只看到自己的祖先，不能让“服务”分支偷看“缓存”分支，也不能让“已”分支看到兄弟节点“仍”。

假设 target 依次确认“服务”和“已”，但在下一个位置选择了“就绪”，而不是 draft 的“恢复”。正式输出就是前缀加上“服务、已、就绪”。“恢复”以及“仍”“缓存”下的候选都没有被采纳，必须丢弃。树形验证一次能检查多条候选路，target 最终提交的仍是一条从根部开始、前后连贯的有效路径。

EAGLE-2 会根据 draft 置信度估算沿途被接受的机会，优先扩展更有希望的节点。置信度只是估计，不能保证 target 接受；低概率分支可能被剪掉，高概率分支仍可能在核验时不一致。[EAGLE-2 论文](https://arxiv.org/abs/2406.16858)说明了动态扩展和树路径只依赖祖先节点的设计。

## 62.6 Greedy 与随机采样

Greedy 场景下，target 每一步都选分数最高的 token。候选树上只有与 target 选择一致的连续路径可以提交；遇到第一个分歧，就由 target 给出正式 token，分歧之后的草稿都丢弃。验收时要对照 target-only 输出，不能只看候选平均接受几个。

随机采样需要按树形 speculative sampling 规则处理 target 和 draft 的概率。EAGLE 原论文逐节点采用接受/拒绝与纠正分布，使输出遵循 target 的目标分布。树上同一位置可以有多个 draft token，所以不能把线性 draft 的 accepted/proposed 比例照搬成树算法的正确性证明。

随机模式下，“分布保持”表示多次采样的概率规律与 target-only 一致，不保证每次运行逐字得到同一句文本。若 runtime 提供近似或放宽验证模式，必须单独标明，不能把它说成精确保持 target 分布。[EAGLE 原论文](https://proceedings.mlr.press/v235/li24bt.html)描述了其 tree sampling 规则和适用语义。

## 62.7 临时状态与提交规则

每个 draft 树节点代表“在某条前缀分支上再接一个候选 token”。服务端还要把它关联到 parent 节点、位置、对应的 feature、KV page 和 grammar/parser 状态。树上这些内容在 target 选中路径之前都属于临时状态。

| 状态对象 | target 核验后怎么处理 |
| --- | --- |
| Token 与对应 KV | 只提交选中路径上连续确认的前缀；兄弟分支和拒绝点之后的节点回收 |
| Feature buffer 与树节点 | 保留下轮需要的正式路径状态，释放不再可达分支 |
| Grammar/parser 与 stream | 按确认 token 更新；候选还没确认前不发给客户端 |
| Usage、stop reason 与工具动作 | 按实际正式输出和结束条件更新；工具调用还需完成解析与宿主权限检查 |

EAGLE/EAGLE-3 的节点、KV 页和 feature tensor 如何分配属于实现细节，但必须能区分正式路径和候选分支。若未核验 token 已经发给客户端，或候选工具调用已触发外部动作，之后释放 KV 无法撤销那些副作用。

## 62.8 版本 manifest

接入前先准备一份能复现的 manifest：

- target 模型标识与 revision、候选模块标识与 revision、两者 checksum。
- tokenizer、特殊 token 和 chat template 的版本。
- EAGLE 模块读取的 target feature 层、shape、position 语义和 token embedding/LM head 约定。
- 引擎 release/commit、GPU 与 attention backend，dtype/量化及 tensor/pipeline parallel 配置。
- 候选树深度/节点预算、temperature/top-p 等采样设置，以及 grammar/structured output 的支持范围。
- target-only 的固定 prefix 回放结果、开启 draft 后的输出与逐位置核验记录。

当前 vLLM 文档中，EAGLE-3 通常使用和 target 配套的 draft checkpoint；有些 target checkpoint 也会把 draft 放在子目录中。配置形状如下，模型路径和候选数量必须换成该 release 已验证的组合：

~~~bash
vllm serve <target-model> \
  --speculative-config '{"method":"eagle3","model":"<matching-eagle3-draft>","num_speculative_tokens":<N>}'
~~~

[vLLM EAGLE 文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/)同时列出 EAGLE、EAGLE-3 与打包在 target 子目录中的用法；[Speculators EAGLE-3 指南](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/algorithms/eagle3/)提供训练、评估和 serving 入口。能启动只说明加载路径通了，不能替代对 token、树 mask、拒绝回滚和目标 GPU 资源的验证。

## 62.9 性能与工作负载评估

和 target-only baseline 比较时，target、模板、采样参数、硬件、引擎版本和请求集要一致。至少分开测试普通文本、代码、JSON/结构化输出、工具调用、不同上下文长度和并发等级，因为 draft 的可预测性和树验证成本会随请求变化。

树形 draft 的 accepted/proposed 口径尤其容易误导：某个位置可能提出多个互斥 token，最终最多只会选中一条。因此要记录每轮提出的节点数、最终提交 token 数、接受长度（是否含 target 的额外 token）、draft 时间、target verify 时间、树节点峰值和临时显存，并明确每项统计的分母。

同一套测试还要观察 TTFT、TPOT/ITL、端到端时延、输出 tokens/s、p50/p95/p99、错误率和 fallback。先看 per-position 接受情况与 draft/verify profile，再调整候选树深度、宽度和请求调度；最终选择服务目标指标表现最好的配置，不以最大树、最高接受率或论文 speedup 单项做结论。vLLM 工程团队公开测量也显示，最佳候选长度依赖模型和任务；其 AMD/ROCm 环境结果不能直接外推到自己的线上集群。[工程测量与调参说明](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus)。

## 62.10 失败场景与回退

树上的候选被拒绝是正常分支，不是系统故障。需要把拒绝、状态错误和兼容故障分开处理：

| 情况 | 正确处理 |
| --- | --- |
| target 只接受树上的一段前缀 | 提交该连续路径；释放其他分支 |
| 根节点或第一个候选就不匹配 | 按 target 的 greedy 或随机采样规则产生正式 token；继续下一轮，不把拒绝记成请求错误 |
| grammar 限制与树候选路径不兼容 | 对这类请求走已验证的 grammar-aware 路径或 target-only；不要提交解析状态不一致的节点 |
| target timeout、客户端取消或 worker 故障 | 取消剩余 draft，释放临时树状态；只保留最近一次正式提交 |
| target/draft artifact、layer schema 或 engine 不匹配 | 启动时失败并回到已知兼容配置，不静默地假装 EAGLE 已启用 |
| 临时 KV/page 未释放或 stream 重复发送 | 作为状态管理故障检查节点引用、回收和提交日志；不能只切低 acceptance threshold 掩盖问题 |

工具调用需要等 target 确认、语法解析和宿主权限检查完成后再执行。故障演练要核对正式 KV、可见 stream、usage、stop reason 和外部动作是否一致，并确认 fallback 从哪个 committed prefix 恢复。

## 62.11 面试回答与练习

回答“EAGLE 和独立 draft model 有什么区别”时，先说候选从哪里来：独立 draft 运行另一个小模型；EAGLE 类模块利用 target 的中间表示和已采样 token 来提出候选。然后说明这没有取消 target 核验。EAGLE-2 会按上下文调整树枝，EAGLE-3 改为直接预测 token、融合多层表示并在训练中模拟多步 draft。最后比较权重与计算成本、feature 接口绑定、树状态回滚和目标工作负载 benchmark，避免直接宣称某一路线一定更快。

追问“EAGLE-3 接入后 acceptance 上升，能不能上线”时，回答还要检查树上指标分母、draft 与 verify 成本、KV/feature buffer 峰值、p95/p99、grammar/tool-call 正确性和 target-only 对照。若收益只出现在单请求，不代表实际并发下吞吐也提高。

练习：

1. 给定 62.5 的树，假设 target 在第二个 token 处走到“仍”分支，画出哪些 KV 和 feature 可以提交，哪些节点必须释放。
2. 写一份 target 与 EAGLE-3 draft 的 manifest，列出模型 revision、层接口、tokenizer/template、并行配置和采样模式。
3. 设计一个 target-only、独立 draft、EAGLE-3 三组对照压测；说明树形候选下 acceptance rate 的分母，并写出最终选型指标。

## 62.12 本章小结

EAGLE 把候选生成建立在 target 的中间表示和已采样 token 上；EAGLE-2 按上下文动态调整候选树；EAGLE-3 直接预测 token、融合 target 多层表示，并训练候选模块模拟自己的多步输出。三者都需要 target 核验候选，并只提交确认路径上的前缀。树结构会增加 mask、KV、feature 和 grammar 状态管理；版本 manifest、随机采样正确性、回滚边界和同负载端到端 benchmark 共同决定它是否适合部署。

## 本章面试题

**Q1：EAGLE 与 EAGLE-3 的基本思想是什么？**
回答要点：EAGLE 用特征级/隐藏状态级草稿头/轻量模块/对齐目标预测多个候选，再交目标模型验证/接受/拒绝/修正；EAGLE-3 改训练/特征/头/多步/对齐/损失/结构等提升接受/质量/效率（具体以论文/代码/版本）；是 speculative draft 路线，不是目标模型/精度/安全保证。

**Q2：EAGLE 的特征级草稿与 token 级小模型 draft 有什么不同？**
回答要点：token 级 draft 要完整小模型/输入 token/前向/权重/显存；特征级用目标模型隐藏状态/特征+轻量头/模块预测候选，可能更轻/对齐更好但依赖目标 hidden/接口/层/训练/版本/兼容/特征提取/缓存；资源/接受/质量/实现不同，需论文/实现/负载验证。

**Q3：EAGLE/EAGLE-3 怎样进入验证/接受流程？**
回答要点：目标/特征→草稿头/模块生成多候选/树?→目标模型并行/逐步验证/correction/接受/拒绝/回退/采样；需要候选/位置/KV/注意力/树 mask/批/调度/流式/停止/约束/温度/采样；验证需保持目标分布/质量；草稿失败/不兼容/超时/回退；接口/资源/版本。

**Q4：EAGLE 的树状候选/多分支/批量 draft 怎样工作，代价是什么？**
回答要点：可生成树/多候选/多步/并行验证/选择路径；提高接受/覆盖/吞吐但增加候选数/验证/KV/位置/mask/调度/显存/批/复杂度/浪费/尾；draft 质量/预算/停止/树构造/剪枝/选择/目标验证；不同版本/实现/任务接受/收益需测。

**Q5：EAGLE 草稿头需要哪些训练/对齐/资源？**
回答要点：训练数据/目标模型/隐藏特征/层/命令/权重/损失/多步/对齐/域/任务/阶段；草稿头参数/显存/加载/版本/与目标权重匹配/tokenizer/模板/量化/精度；训练/推理库/硬件/工具/许可；更新目标模型需重新训练/兼容/回归/部署/回滚，不能任意配对。

**Q6：EAGLE/EAGLE-3 在 serving 中怎样与调度/批/KV 结合？**
回答要点：草稿/候选/验证/接受作为每步或批内流程；请求/批/KV/位置/掩码/树/长度/停止/采样/约束/取消/超时；draft 资源/显存/批/并行/内核/通信；调度需知道候选/预算/回退/尾；与 continuous/chunked/PD/前缀/多模型/协议/观测/安全交互；框架支持/版本。

**Q7：EAGLE 的收益为什么依模型/任务/负载/硬件/参数？**
回答要点：目标模型/draft 对齐/接受长度/任务/领域/温度/采样/输出长度/批/大小/目标是否带宽受限/候选树/验证/显存/KV/内核/硬件/实现/版本/约束/工具/多轮；小 batch/低接受/资源紧可能负收益；需固定条件测吞吐/TTFT/TPOT/尾/质量/成本/失败/回滚。

**Q8：EAGLE/EAGLE-3 质量/安全/兼容风险有哪些？**
回答要点：草稿/验证/采样/树/批/数值/版本/目标/头错配可能偏差/错误/输出/格式/工具/内容安全；验证保证/设计是否严格；目标/草稿权重/许可/隐藏/接口/框架/模型更新/量化/并行/批；质量回归/安全/红队/观测/回滚；不能只信“已训练/验证”。

**Q9：怎样评估/部署 EAGLE-3 方案？**
回答要点：需求/目标模型/draft 头/权重/版本/框架/硬件/负载/SLO/预算→同条件对照（无投机/token draft/其他）→接受长度/候选/吞吐/TTFT/TPOT/尾/显存/KV/成本/质量/约束/安全/失败→灰度/回滚/监控/容量/运维/许可/兼容/证据；说明版本/假设/未验证。

**Q10：面试中怎样讲 EAGLE/EAGLE-3？**
回答要点：特征级草稿/头/训练对齐→候选/树/验证/接受/回退→serving 调度/KV/批/流/约束/资源→收益条件/风险/评估→与 MTP/独立 draft 区别→版本/接口/边界；给场景/指标/假设/未验证，不夸大加速/把论文设置当生产。
