# 第 15 章 Kimi K3/K3.1 Pro：模型发布、长任务 Harness 与证据边界

> 资料边界：本章把 [Kimi K3 发布文章](https://www.kimi.com/en/blog/kimi-k3)及其[技术报告和官方仓库](https://github.com/MoonshotAI/Kimi-K3)作为 2026-09 的基线，再用 [Kimi K3.1 Pro 发布资料](https://www.kimi.ai/en/blog/kimi-k3-1-pro)、固定 Hugging Face revision、[Kimi API Quickstart](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart)和 [Kimi Code 模型文档](https://www.kimi.com/code/docs/en/kimi-code/models)补充截至 2026-12-04 可见的版本证据。论文用于解释 KDA 与 Attention Residuals 的一般机制；发布方 benchmark、固定权重 metadata、实际权重加载和独立复现仍按各自证据边界区分。

## 15.1 为什么模型发布文章不能直接当作架构报告

先看一个合成的代码任务：服务重启后，缓存刷新偶尔仍读到旧值。任务仓库固定在 `repo@abc123`，验收条件是修复后目标回归测试通过、相关测试通过、改动只留在隔离工作区；不得连接生产缓存、读取其他租户数据或直接推送代码。这个例子是用来走查证据链的教学设定，不是 Kimi 的实测结果。

如果 K3.1 Pro 在这项任务上给出一个看起来合理的补丁，面试官追问“这证明了什么”，不能只回答“模型会写代码”。还要说明当时用的是哪个模型 ID 和 effort，Harness 怎样保留工具消息并限制权限，测试跑在哪个仓库快照和环境里，验证器检查了什么，以及超时后怎样恢复。模型发布文章、模型卡、API 文档、任务 benchmark 和本地运行记录分别能回答其中一部分。

模型发布文章通常同时承担三种任务：告诉用户模型能做什么，告诉工程师怎样接入，告诉研究者团队认为哪些技术值得关注。这三种信息的证据强度不同。

Kimi K3 发布文章提到总参数、原生视觉、百万 token 上下文、Kimi Delta Attention（KDA）、Attention Residuals（AttnRes）、Stable LatentMoE、量化感知训练和长任务 Agent 限制。这些信息足以建立研究路线，却不足以单靠文章计算每层张量形状、复现完整训练配方或断言线上实现细节；后续 K3 技术报告和固定配置补上了部分架构证据，K3.1 Pro 又是一个单独的模型与接口版本。

阅读时应先建立“字段—证据”表：

| 字段 | 当前可说的内容 | 仍需什么证据 |
| --- | --- | --- |
| 模型名称与发布文章 | K3 和后训练版本 K3.1 Pro 有各自的模型卡、接口名和资料快照 | 固定模型 ID、revision、provider 与请求合同 |
| KDA、AttnRes 与稀疏注意力 | K3 报告/配置给出 KDA 与 Gated MLA 基线；K3.1 Pro 固定模型卡把 24 个 Gated MLA 层替换为 Gated DSA | 目标 runtime 的实际 kernel、状态布局和性能验收 |
| Stable LatentMoE、量化、SiTU 等 | 报告和配置披露了部分模型字段 | 完整训练配方、代码路径和消融仍未公开 |
| 长上下文与视觉 | 官方材料描述 1M 上下文与多模态入口 | 任务级有效检索、视觉 token 预算和环境内成功率 |
| DeepSWE/Terminal-Bench 等分数 | 绑定模型版本、发布方 benchmark、harness 和推理档位 | 同版本、同 harness、同任务快照的独立复测 |
| 权重与许可证 | K3 与 K3.1 Pro 均有公开仓库和各自许可证；K3.1 Pro 的固定 metadata 可追溯 | 本地权重加载、目标硬件运行和完整任务复现 |

这张表的作用是防止两个常见错误：把“提到某技术”写成“所有层都采用该技术”，把“某次 benchmark 得分”写成模型在任何环境下的稳定能力。后文分别标记 K3 首发快照和 K3.1 Pro 补充资料，不能把不同时间、模型或产品接口的字段拼成一份配置。

## 15.2 把长任务看成模型、Harness 和环境的合成

沿着刚才的缓存缺陷任务走一遍，先看系统实际做了什么：

1. Harness 把固定仓库快照、任务要求、禁止事项和工具定义发给模型。工具可能包括只读文件、运行指定测试、在隔离工作区编辑文件；模型本身并没有因此获得生产环境权限。
2. 模型返回一个工具调用，例如运行缓存回归测试。Harness 先检查参数是否符合 schema、路径是否落在工作区、当前权限是否允许，再启动测试并保存退出码、日志引用和运行环境。
3. Harness 把工具结果与原调用关联后交回模型。模型根据失败证据提出补丁；Harness 在同一个隔离工作区应用补丁，再运行约定的测试。
4. 验收器检查目标测试、相关测试、差异范围和最终仓库状态。只有这些外部证据满足任务契约，系统才报告任务通过；模型的自然语言自述不替代验证。
5. 如果进程在工具调用前后崩溃，Harness 先根据持久化状态判断该调用尚未执行、已完成，还是结果未知。对未知状态的写操作，先查询外部状态或幂等键，再决定恢复，不能看到超时就盲目重跑。

对 Kimi API 来说，模型返回的完整 assistant 消息要留在下一轮历史中，工具结果还要带回相同的 `tool_call_id`。用本例的合成 ID 表示，就是 `assistant.tool_calls[id=call_7] → tool(tool_call_id=call_7) → 下一次 API 请求`。这条关联让模型知道哪份测试输出对应哪次调用；它不会替 Harness 检查权限或证明测试通过。

这是本章后文的主线：模型负责提出下一步，Harness 负责协议、权限和恢复，环境执行动作，验证器检查结果。该例是合成走查，不表示 Kimi 已经在该任务或某个生产系统中运行。

用紧凑形式表示，任务结果依赖模型版本、Harness、执行环境、可用预算和任务分布：$R=F(M,H,E,B,D)$。例如模型相同但 Harness 丢掉了工具调用字段、测试容器不同或时间预算减半，得到的成功率、错误类型和单位成功成本都可能变化。公式只是在压缩刚才的因果关系，不是单独的性能定律。

在这条轨迹里，K3.1 Pro 的 API 和 Kimi Code 也不能混作同一入口：API 使用 `kimi-k3.1-pro` 并有自己的多轮消息合同；Kimi Code 使用 `k3.1-pro` 等产品 ID，并定义自己的 effort 默认值和会话切换建议。把产品接口、模型权重和运行环境分别记清，后续结果才可复核。

怎样把这些字段保存成可恢复的 checkpoint、压缩上下文并重放 trace，见[第二十册第 17 章《Long-running Agent 与 checkpoint》](../../book-20-agent-harness-runtime/chapters/17-long-running-agent与checkpoint.md)、[第 18 章《Context Folding》](../../book-20-agent-harness-runtime/chapters/18-context-folding上下文折叠.md)和[第 9 章《Trace 日志回放与可观测性》](../../book-20-agent-harness-runtime/chapters/09-trace日志回放与可观测性.md)；本章聚焦具体模型与产品接口提供了什么证据。

## 15.3 保留思考历史是协议契约，不是把隐藏思维全部暴露

“保留思考历史”容易被误解成把模型内部的全部 chain-of-thought 原样发送给下一轮。工程上更稳妥的定义是：按所用 API 的合同保留下一步决策所需的消息字段和可验证状态，例如已经确认的事实、未解决假设、工具 observation、代码 diff、验证结果和待执行动作。K3.1 Pro 的公开 API 明确列出 `reasoning_content` 和 `tool_calls`，不能据此推断其他模型会提供相同字段，也不能把一个接口字段泛化成对隐藏推理的通用要求。跨模型状态抽象和隐藏推理边界见[第十六册第 15 章《Preserve Thinking 与推理状态》](../../book-16-reasoning-models/chapters/15-preserve-thinking与推理状态.md)。

把缓存缺陷任务暂停在“补丁已写入，但回归测试还没跑完”这一刻。一次可靠恢复至少要能回答下面几件事：

| 需要恢复的内容 | 本例中的值或状态 | 为什么不能只靠一句摘要 |
| --- | --- | --- |
| 目标和边界 | 修复缓存刷新回归；禁止访问生产、跨租户读取和推送 | 摘要若漏掉禁止事项，恢复后的模型可能提出不被允许的动作 |
| 已确认事实 | 基线是 `repo@abc123`；目标测试曾失败；补丁已写入隔离工作区 | 必须区分测试观察、模型猜测和已落盘变更 |
| API 对话状态 | Kimi API 返回的完整 assistant 消息，以及各工具结果对应的 `tool_call_id` | 只留可见 `content` 可能丢掉待执行调用或协议字段 |
| 外部执行状态 | 测试运行中、已结束或结果未知；写操作的幂等键和回执 | 模型对“刚才做了什么”的记忆不能证明外部动作是否发生 |
| 版本和资源 | 模型 ID、effort、Harness/schema 版本、workspace revision、剩余预算 | 这些值变化会影响复现、权限和后续成本 |

如果需要压缩成内部状态，可记作 $s_t=(g_t,f_t,h_t,p_t,b_t,r_t)$：目标约束、已确认事实、未验证假设、计划、预算，以及权限/版本。这个写法只是清点信息类别；生产 checkpoint 还要保存原始消息、工具回执、artifact 与它们的版本引用。上下文压缩的目标不是让摘要最短，而是让下一步在关键事实上与完整历史保持一致。

跨模型切换时至少要检查：

- 新模型是否理解旧模型的 role、tool call 和 observation schema；
- reasoning item 是否需要回传，哪些字段属于可见协议；
- tokenizer、chat template、工具名称和参数是否兼容；
- 旧 trace 中的未完成副作用是否已查询状态；
- 新模型的主动性是否会触发额外工具调用或越权风险。

如果这些契约没有检查，切换失败很难归因于模型能力还是状态丢失。

## 15.4 从 KDA/AttnRes 论文学习机制，但不移植 K3 配置

看长任务时，先区分两个容易混淆的问题：模型怎样处理**输入序列里的历史 token**，以及模型怎样组合**网络前面各层产生的表示**。Kimi Delta Attention（KDA）处理前者，Attention Residuals（AttnRes）处理后者。它们都叫 attention，却不沿同一条轴工作。

KDA 不像普通全注意力那样为每个历史 token 都保留一条可直接扫描的 key/value 记录；它按 token 顺序更新一个有限形状的数值状态。一次更新可沿四个动作理解：当前 token 产生 query、key、value 和门控；门控先衰减状态中的旧关联；当前 key 从衰减后的状态读出已有值，并把目标值与已有值之间的差写回；最后当前 query 从更新后的状态读出本 token 的结果。可以把它理解成不断更新的压缩关联表，但它不是保存原文的文本摘要，也不能保证从压缩状态中精确找回任意旧 token。机制的数学定义见 [Kimi Linear 论文](https://arxiv.org/html/2510.26692v2)；逐步解释的教学材料可参考 [KDA 从头讲解](https://simondong1.github.io/linear-attention.html)，实际读法和适用边界仍以论文机制为准。

回到 `repo@abc123`：如果模型在长上下文里讨论过某个函数的旧实现，Harness 仍应在当前工作区重新读取文件、搜索调用点并运行测试。仓库和测试输出是可检查的证据；模型内部的 KDA 状态不是源代码索引，也不是验收依据。KDA 的有限状态能减少按 token 保存历史的需求，代价是工程系统必须为精确查找保留外部证据路径。

AttnRes 沿另一条轴工作。以某个 token 进入当前子层为例：模型列出该 token 的 embedding 和前面各子层输出；当前子层对应的可学习 pseudo-query 与这些来源的归一化表示计算匹配分数；softmax 把分数变成权重，再用这些权重加权原始来源，形成当前子层的输入。pseudo-query 按目标子层共享，但来源表示随 token 而变，因此不同 token 可以得到不同的深度权重。普通残差连接则把前面子层的更新按固定方式相加；Block AttnRes 把若干子层分组，组内保留普通加法，组间再选择块表示。它改变的是网络深度方向的信息路由，不会让模型重新读取用户之前说过的原文，也不会持久化工具结果或代码 diff。机制见 [Attention Residuals 论文](https://arxiv.org/abs/2603.15031)；[Raschka 的结构图解](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/)可帮助对照普通残差、Full AttnRes 和 Block AttnRes。可以用下表区分：

| 机制 | 读写的对象 | 主要作用 | 不能替代 |
| --- | --- | --- | --- |
| KDA | 序列中逐 token 更新的有限数值状态 | 压缩处理长序列历史，控制逐 token 状态开销 | 仓库搜索、精确引用、外部 checkpoint |
| AttnRes | 同一 token 在网络较早深度产生的子层表示 | 学习深度方向的组合权重 | 会话记忆、工具回执、跨请求恢复 |
| Harness 外部状态 | 消息、工具调用、文件差异、测试和权限回执 | 让任务可审计、可恢复、可验收 | 模型内部的序列计算 |

Kimi Linear 论文用于解释 KDA 的一般机制，AttnRes 论文和技术讲解用于区分普通残差与深度方向选择；这些机制材料不证明任何 K3/K3.1 Pro serving 实现已达到特定延迟或质量。论文里的 head dimension、层比例、初始化、kernel 和训练规模也不能自动移植到 K3。评估时要按目标实现测状态大小、精确检索、prefill、decode、通信与任务质量，而不能从“固定状态”直接推导线上加速比。

## 15.5 评测数字怎样读才不夸大

发布文章中的分数至少要绑定五类条件：模型 revision、harness、环境硬件、推理档位和任务版本。若文章脚注说明不同测试混用了 H100/H20 或发生 fallback，就不能把所有分数拼成同条件排行榜。

建议把一次评测记录成结构化行：

```text
model_revision, harness_revision, environment, effort,
task_set, input_tokens, output_tokens, tool_calls,
success, failure_reason, latency, cost, fallback
```

评测报告还应区分绝对成功率和相对提升。若基线成功率是 $20\%$，候选是 $30\%$，相对提升是 $50\%$，绝对提升却只有 10 个百分点。长任务中，工具次数、恢复成功率和单位成功成本常常比单一平均分更能解释上线价值。

K3 首发文章给出的是一组当时的产品接入快照：Kimi Work 桌面端要求 3.1.0 或更高版本，Kimi Code 通过 `/model` 选择 K3，Kimi API 的模型名为 `kimi-k3`；文章列出的价格是 cache-hit 输入 $0.30~\mathrm{USD}/\mathrm{MTok}$、cache-miss 输入 $3.00~\mathrm{USD}/\mathrm{MTok}$、输出 $15.00~\mathrm{USD}/\mathrm{MTok}$，并自报 Mooncake 分离式推理架构在编码工作负载上的缓存命中率超过 $90\%$。这些字段属于 K3 发布时的价格与产品快照，不是当前 K3.1 Pro 费率、普遍命中率或独立性能保证。

截至 2026-12-04 的产品文档中，Kimi API 使用 `kimi-k3.1-pro`，Kimi Code 使用 `k3.1-pro`；二者不可只凭显示名称混写。API Quickstart 写明 `reasoning_effort` 支持 `low`、`high`、`max`，默认 `max`；Kimi Code 文档则给 K3.1 Pro 的默认档位写为 `high`，并说明关闭思考会被拒绝。默认值属于各自产品接口，部署时应按实际 provider 和协议记录；接口细节见 §15.13。

同一脚注规定文章中的 K3 benchmark 使用 `reasoning effort=max`、`temperature=1.0`、`top-p=1.0`，且不同基准分别采用 Kimi Code、Claude Code 或 Codex harness。没有这些条件时，只能引用“发布方报告了某个分数”，不能重算或横向合并。

下面的零依赖 demo 用三条 toy 记录检查一个常见错误：把不同 harness 或硬件下的分数放进同一张排名表。只有比较键完全一致时，程序才把结果标为可比。

状态：静态审阅，未运行（2026-12-04）。示例只对给定的三条合成记录比较 harness、硬件、effort 与任务集，不检查真实模型或服务端路由。

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalRow:
    model: str
    harness: str
    hardware: str
    effort: str
    task_set: str
    score: float


def comparable(left, right):
    keys = ("harness", "hardware", "effort", "task_set")
    return all(getattr(left, key) == getattr(right, key) for key in keys)


baseline = EvalRow("baseline", "mini-swe-agent-v1", "H100", "max", "tasks-v2", 0.20)
same_setup = EvalRow("k3", "mini-swe-agent-v1", "H100", "max", "tasks-v2", 0.30)
different_setup = EvalRow("k3", "kimi-harness-v2", "H20", "max", "tasks-v2", 0.34)

assert comparable(baseline, same_setup)
assert not comparable(baseline, different_setup)
absolute_lift = same_setup.score - baseline.score
relative_lift = absolute_lift / baseline.score
print(round(absolute_lift, 2), round(relative_lift, 2), comparable(baseline, different_setup))
```

输出 `0.1 0.5 False`：同条件下是 10 个百分点的绝对提升、$50\%$ 的相对提升；不同 harness 与硬件的 $34\%$ 分数不能直接加入这组比较。真实评测还应把工具调用、输入/输出 token、延迟、成本、fallback 和失败原因加入比较键或结果分层。

## 15.6 常见误区与面试追问

**误区一：发布文章列出的每个技术都已在 K3 的所有层实现。** K3 技术报告和固定配置给出 $3:1$ KDA/Gated MLA、Block AttnRes 与 Stable LatentMoE 的部分配置；K3.1 Pro 的固定模型卡则显示 24 个 Gated MLA 层替换为 Gated DSA。即使层计数公开，也不能据此补写完整训练 recipe、所有 kernel 版本或线上复现结果。

**误区二：百万 token 上下文等于能可靠检索百万 token。** 接口容量、有效检索、压缩误差、位置偏差和 serving cache 是不同指标。

**误区三：保留思考历史就是暴露全部隐藏推理。** 工程需要的是可验证的结构化状态和协议兼容，不是无条件复制隐藏 token。

**问：为什么 K3 的 DeepSWE 分数不能直接和榜单快照比较？**

答：两者可能使用不同模型 revision、harness、硬件、effort、任务版本和 fallback。应先锁定这些条件，再比较绝对成功率、失败类型、工具成本和恢复行为。

**问：KDA 和 AttnRes 是否解决同一个问题？**

答：不是。KDA 沿序列维护递归状态，AttnRes 沿网络深度选择历史表示；一个主要影响长序列状态访问，一个主要影响残差流和深度信息路由。两者可以组合，但需要独立消融。

面试时可以沿缓存缺陷任务组织回答：先说明固定模型 ID、API/Code 入口、effort、Harness 和仓库快照；再讲工具调用怎样校验、运行结果怎样带回、哪些测试和差异构成通过证据；最后说明超时会先查回执和未知副作用，再决定重试。这样表达的是可复核的工程方案，不需要把教学案例说成自己的项目经历。

## 15.7 小练习

1. 为一个跨模型迁移的代码任务写 state manifest，标出哪些字段可压缩、哪些字段必须保留原始引用。
2. 设计 KDA、全注意力和混合路径的同预算评测，加入精确检索、TTFT、TPOT、缓存字节和恢复成功率。
3. 给一组带 fallback 的 benchmark 结果，分别计算绝对提升、相对提升和单位成功成本，并说明哪些比较不可比。
4. 阅读 Kimi K3 发布文章，把每个技术字段标成“发布文章披露”“论文机制”“待核验配置”三类。

## 15.8 K3 首发资料的阶段性结论

Kimi K3 的公开资料把 KDA、AttnRes、稀疏专家、低精度训练和长任务 Agent 放在同一个系统叙事中。2026-09 的技术报告让 $3:1$ KDA/Gated MLA、8 个 Block AttnRes、Stable LatentMoE 路由和 XTML 消息模板进入“官方报告明确披露”层；它仍没有公开完整训练数据、所有 kernel 版本和独立线上复现。后续 §§15.9—15.13 补充固定 artifact、runtime 与 K3.1 Pro 证据，模型能力仍须和实际运行环境分开判断。

## 15.9 技术报告补证：协议不是隐藏状态的字符串拼接

K3 技术报告的[附录 F](https://arxiv.org/html/2607.24653v2)把工具交互写成 XTML（eXtensible Token Markup Language）消息模板，用 `[open]`、`[sep]`、`[close]` 和 `[end_of_msg]` 等专用 token 标出结构边界。这样做的工程目的，是让流式解析器能识别消息、选项和工具调用的边界，不必依赖普通文本中容易混淆的标点。报告还把选项分成不同作用范围：工具声明和 reasoning effort 作为全局选项，`tool_choice` 与 `response_format` 作为单次请求选项；后续加入的 `tool-declare` 消息可以扩展会话中的工具集合。

助手消息正文分成 `think`、`response` 和 `tools` channel：分别承载推理轨迹、面向用户的回答和工具调用。并行工具调用使用 `tool/index` 标识，工具结果重复对应标识并按调用顺序出现。若缓存缺陷任务的一次模型响应同时请求读取文件、运行测试，Harness 必须把两个调用结果分别交回正确的索引；把它们合并成一条无来源的日志，后续模型就可能把测试输出误当成文件内容。K3 的 XTML 结构是该模型报告描述的消息模板，不是 MCP、A2A 或 K3.1 Pro API 的字段标准。K3.1 Pro API 有独立的 `tool_call_id` 往返合同，具体见 15.13；两边都需要正确关联消息，但字段不能互换。

因此，缓存缺陷任务的可恢复协议状态至少应能追到模型/模板版本、channel、工具索引或 API call ID、工具 schema 版本、reasoning effort、权限决定和外部执行回执。只保存最终可见回答，会让恢复流程失去待执行动作或工具结果的归属。跨消息工具协议可对照[第十六册第 19 章《Interleaved Thinking 与工具协议》](../../book-16-reasoning-models/chapters/19-interleaved-thinking与工具协议.md)和[第二十二册第2章：工具调用往返与结果关联](../../book-22-tool-protocol-ecosystem/chapters/02-工具调用往返与结果关联.md)。

报告还披露 K3 的长轨迹训练包含 web search、专业知识工作、软件工程与 kernel 优化、vision-in-the-loop、持久助手、web development 和 autonomous execution；轨迹可能包含数百或数千次工具调用和百万级上下文 token。训练基础设施使用 partial rollout、外部 KV-cache retention、adaptive throttling 和可恢复 microVM sandbox。这里能支持“长任务 harness 是模型能力的一部分”的面试论点，但不能把这些环境描述推导成公开的完整 RL loss、数据配比或线上成功率。

对于面试题“为什么 K3 的技术报告比发布文章更重要”，准确回答应是：发布文章给出方向和产品边界，报告给出可核验的配置与设计动机，官方实现仓库给出代码入口，榜单只给出配置级外部观察；四者不能互相替代。K3 License 已覆盖权重、参数、配置、代码和文档，但 README 的“完整权重已发布”仍不等于我们已经确认具体文件和 revision。

## 15.10 从状态 manifest 到 hybrid serving manifest

2026-09-20 的官方实现补证让 K3 的 Agent 问题多了一层容易漏掉的部署状态。Hugging Face API 已固定 revision `f831ab66814297da540d832a5235f8e904f29d06`，并列出 96 个 safetensors 分片；这解决了“模型身份/文件是否存在”的证据问题，但没有证明本地已经加载成功。

K3 的 serving manifest 还必须保存两类不同状态：

1. 模型/协议状态：model revision、reasoning effort、XTML channel、tool/index、schema version、权限决定和未完成副作用。
2. 运行时状态：KDA recurrent state、MLA attention cache、prefix-cache block、DCP/TP/TEP/DEP/PP 拓扑、KV dtype、backend 和 GPU/driver。

[vLLM 的 K3 serving recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3)明确 K3 是 hybrid 模型：MLA attention 与 KDA recurrent state 由两个 KV-cache group 管理；Blackwell 配置在启用 prefix caching 时用 `--prefix-match-unit 128` 细化 prefix 匹配边界，该参数在未启用缓存时不起作用；decode-heavy 场景可选择 DCP 跨 TP rank 分片 decode cache。recipe 还提醒 K3 偶尔产生 parser 不期望的 tool-call 格式，因此“模型输出了 tool call”仍必须经过 schema validation、retry/idempotency 和 verifier。recipe 是会更新的部署范例，参数应按目标 runtime 版本核对。

对 K3.1 Pro，还要把稀疏注意力索引缓存加入运行时清单。[固定模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/6d0a0202956796543364d666ab19c6ad1a494ee1/README.md)报告 69 个 KDA 层和 24 个 Gated DSA 层；[vLLM 团队的实现说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-11-04-kimi-k31-pro.md)进一步解释，在其 serving 路径中，每个 DSA 层既有 MLA latent cache，也有按 token 保存的 index-key cache，KDA state 则按请求保存。索引器为查询给历史 token 打分并选出 top-2,048，再让稀疏注意力读取选中位置的 latent。这个描述支持理解 vLLM 的缓存组织，不等于所有 provider 都采用同一布局或获得同样性能。

把主案例的 Harness 重启放到这里：如果模型对话和文件差异都已落盘，但服务进程的 KDA state、MLA latent cache、DSA index keys 或其拓扑/dtype 不匹配，runtime 可能无法复用旧计算；最安全的处理要么按兼容 manifest 恢复，要么从可验证的请求前缀重建，并重新核对未完成的工具副作用。本章没有证据说明 Kimi 托管 API 暴露或保证这些底层缓存可由客户恢复。

面试中可以用下面的因果链回答长任务故障：

```text
模型 revision/config
    -> KDA state + MLA cache
    -> prefix/DCP/parallel topology
    -> tool parser/schema/permission
    -> execution receipt
    -> verifier/artifact
```

如果只保存最终文本，可能丢失 reasoning/tool 状态；如果只保存 GPU KV state，可能无法重放权限和工具副作用；如果只验证 parser 成功，又不能证明工具真的执行或 artifact 正确。K3 的可恢复 Agent 必须同时审计协议状态、缓存状态和外部执行状态。

## 15.11 用固定 manifest 审计长任务恢复

继续看同一任务：假设一次恢复演练中，进程在 `run_tests` 返回前重启。恢复服务发现模型仓库 revision 没变，但 Harness 的工具 schema 已从 v3 升到 v4，运行记录中的旧 `tool/index` 仍处于 `running`。这时不能直接恢复旧模型请求，更不能重新执行一遍可能产生副作用的调用；应先核对模型 artifact，再查询工具执行收据，确认测试是否真正启动、结束或仍然未知，然后决定继续、重建上下文还是转人工处理。

因此，“恢复一个 Agent 会话”至少包含两类互不替代的检查。第一类是模型 artifact：revision、config、分片总数、tensor key、packed weight/scale 配对和量化格式。第二类是运行时与任务状态：XTML channel 或 API message、工具 schema、权限决定、KDA recurrent state、MLA/DSA cache、prefix-cache block、workspace revision、sandbox checkpoint 和未完成副作用。

固定 [`config.json`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json) 描述了 93 层模型、专家配置和量化字段；配套的 [safetensors index](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/model.safetensors.index.json) 把 497,220 个 tensor 名映射到 96 个分片。这些元数据可以帮助检查模型清单和 revision 是否一致，却不表示任何人已下载 TB 级权重，也不证明目标 GPU kernel、完整加载或线上服务通过验收。checkpoint 还必须同时保存运行时状态；不能用 artifact 清单替代 KDA/MLA 缓存、工具权限和未完成副作用的检查。

恢复故障的演练应分别注入：

1. index 与 config revision 不一致；
2. 某个 expert shard 或量化 scale 缺失；
3. MLA/DSA cache 存在但 KDA recurrent/conv state 缺失；
4. KDA state 存在但 prefix-match unit、KV dtype 或 backend 不一致；
5. XTML tool/index 被重排、API schema 版本变化或未完成副作用未知；
6. 模型输出可解析但 artifact verifier 失败。

前四类属于模型/serving 状态门禁，后两类属于 Agent 协议/执行门禁。把它们都归结为“模型上下文丢了”会让故障无法归因，也容易导致系统在外部副作用未知时错误重试。

## 15.12 2026-09-23 K3 榜单历史快照：指标、限制与可比性

2026-09-23 的 K3 榜单页面复核当时没有发现新的 canonical 模型，也没有发现官方 artifact revision 变化；这句话只描述那个时间点，不代表当前榜单状态。AA `max` 的 Intelligence Index、速度和成本是第三方/provider 观察字段；当时 DataCurve 的 `309/451`、Pass@1/Pass@4、平均 token、steps 和成本属于 `mini-swe-agent + tools + environment + verifier` 系统。面试回答中应把它们写成两本不同的账，不能把 Pass@4 写成裸模型准确率。

官方发布材料中的“约 `2.5x scaling efficiency`”同样应标为发布方声明。若没有相同硬件、序列长度、backend、warmup/迭代、harness、任务集和 verifier 的复现，就不能把它当成普遍吞吐或质量提升。发布评测混用了 Kimi Code、Claude Code、Codex，以及 H20/H100 和 compaction 条件，跨表格拼接排名会把 harness 差异误当成模型差异。

K3 发布资料还给出了三个直接影响长任务设计的限制：preserved thinking history 需要按协议原样保留结构化思考/工具历史；中途从其他模型切换到 K3 可能造成质量不稳定；模型可能 excessive proactive。第一项进入 replay/schema 账本，第二项进入跨模型迁移门禁，第三项进入权限、预算和 verifier，而不是简单归咎于“上下文不够长”。K3.1 Pro 有自己的消息回传和会话切换接口合同，具体见下一节。

面试中可以用一句完整结论收口：**截至 2026-09-23，K3 的该组榜单观察未见官方 revision 变化；这不是当前状态保证，也不能证明目标硬件上的完整权重加载、双状态恢复或生产 Agent acceptance。**

## 15.13 K3.1 Pro：后训练、稀疏注意力与接口状态的版本更新

Kimi 在 2026-10 发布 K3.1 Pro，并将它描述为 K3 的后训练版本，称训练栈在 RL 框架、长上下文推理、训练效率、sandbox、rollout 调度和环境质量检查方面有改进。这里能确认的是发布方对训练方向的说明，不能据此还原完整数据配方、奖励函数或训练规模。K3.1 Pro 权重后来出现在公开的 Hugging Face 模型仓库；为避免动态 `main` 漂移，本节将结构字段固定到 revision [`6d0a0202956796543364d666ab19c6ad1a494ee1`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/6d0a0202956796543364d666ab19c6ad1a494ee1)。仓库存在与 metadata 自洽不等于本地已完成权重加载。

固定模型卡把 K3.1 Pro 列为 2.8T 总参数、104B 激活参数、93 层、896 个专家、每 token 选择 16 个专家，支持最高 1M token 上下文；注意力由 69 个 KDA 层和 24 个 Gated DSA 层组成。与 K3 的配置相比，模型卡说明这 24 个全注意力 Gated MLA 层被 Gated DeepSeek Sparse Attention（Gated DSA）取代；固定 config 的 index top-k 为 2,048。K3.1 Pro 因此不只是把 K3 的后训练成绩换了名字：至少在公开配置层面，注意力路径也有版本变化。这个配置仍不能证明某个 serving backend 已实现相同路径、缓存布局或性能。

发布方称 K3.1 Pro 在内部 Kimi Code Bench 3.0 Long-horizon 得分 $61.2\%$，K3 为 $55.95\%$；若只做算术比较，差值为 $61.2\%-55.95\%=5.25$ 个百分点，相对 K3 报告值约为 $5.25/55.95\approx9.4\%$。这不是独立复现或统计显著的提升估计。模型卡脚注说明 K3.1 Pro 使用 Claude Code harness，比较模型按各自 max-effort 设置，专有模型测试还可能发生 fallback；公开材料没有提供足以重建所有运行的任务日志和不确定性区间。因此这两个百分数适合作为发布方报告的版本间信号，不能单独证明 K3.1 Pro 在任意 harness 上都稳定提升。同一发布资料中的 Terminal-Bench 4.0 为 $65.7\%$，也绑定 Claude Code harness；与取自发布文章或官方榜单的其他模型分数并列时，不构成完全同条件的受控比较。

接口字段也必须绑定产品。截至 2026-12-04，Kimi API 文档列出 `kimi-k3.1-pro` 与 `kimi-k3.1-pro-highspeed`；前者的 `reasoning_effort` 支持 `low/high/max`，默认 `max`。Kimi Code 文档使用 `k3.1-pro` 与 `k3.1-pro-highspeed`，默认 effort 为 `high`，只支持思考模式。名称相近不代表是同一个路由或请求合同，部署记录应保存实际产品入口和请求 ID。

Kimi API 的多轮对话和工具调用要求把 API 返回的完整 assistant 消息原样回传，不能只保留 `content`；流式接口把 `reasoning_content` 与面向用户的 `content` 分开，结构化输出应解析后者。调用工具时，还要把每个工具结果带着原 `tool_call_id` 加回消息，再请求模型继续。这里讲的是 Kimi API 的公开协议字段，不代表所有模型都必须暴露或回传相同的思考字段。

Kimi Code 文档建议切换模型或 effort 时新建会话，因为切换会使上下文缓存失效并增加重新 prefill 的用量；拼错模型 ID 可能静默回退到 K2.8 Preview 的无思考版本。文档把 Highspeed 描述为模型输出约快 2–3 倍、额度消耗约为两倍，同时说明它只加快模型生成，文件读写和测试脚本不会因此变快。回到缓存修复任务：若时间主要花在测试运行，切换 Highspeed 未必能明显缩短总耗时。上述速度与额度是截至核验日的产品文档声明，不是独立测量。

长任务的实验记录至少应把 model/API ID、权重 revision（若本地运行）、产品 provider、protocol、reasoning effort、harness 与 task-set revision、环境/硬件、预算、fallback 和上下文压缩策略放在同一条 manifest 中。少了其中一项，复现差异可能来自模型，也可能来自接口路由、会话状态或执行环境。

本节的版本证据入口包括 [K3.1 Pro 官方发布文章](https://www.kimi.ai/en/blog/kimi-k3-1-pro)、[固定模型卡与 config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/6d0a0202956796543364d666ab19c6ad1a494ee1)、[Kimi API Quickstart](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart)和[截至 2026-12-04 核验的 Kimi Code 模型文档](https://www.kimi.com/code/docs/en/kimi-code/models)。工具调用 trace 的持久化与回放设计见[第二十二册第14章：工具调用追踪与审计](../../book-22-tool-protocol-ecosystem/chapters/14-工具调用追踪与审计.md)。发布方资料给出产品与评测声明；它们不替代独立对照、目标硬件实测或线上 Agent 验收。
