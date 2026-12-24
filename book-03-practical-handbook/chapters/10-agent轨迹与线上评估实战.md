# 第 10 章：Agent 轨迹、线上实验与灰度发布

第九章的[离线评测集与评分规则](09-评估与debug实战.md)已经固定下来，但一次失败仍可能有很多解释。对 Agent 来说，最终回答只显示任务有没有完成；轨迹还要说明模型提出了什么、程序放行了什么、工具实际做了什么。本章从一次地址修改任务开始，把这些责任边界分开，并把可复现的失败转成回归样例。

线上评估不是给单条输出打分，而是估计一个候选版本在合格流量中的收益和风险。因此本章先诊断轨迹，再做随机比较，最后把结果转成可执行的扩量、暂停或回退条件。

```mermaid
flowchart LR
    A["Agent trace 与真实回执"] --> B["标注状态转移和约束"]
    B --> C["固定回归集：验证修复"]
    C --> D["Control / Treatment 随机化"]
    D --> E["收益、底线指标、成本与分组结果"]
    E --> F["灰度、暂停或回退"]
    F -->|"失败样例进入下一轮"| A
```

单条轨迹帮助定位失败，回归集帮助确认修复是否重复有效，线上实验估计真实用户流量中的效果。三种证据回答不同问题，不能互相替代。下面的数字只演示事件、分母和决策过程；指标、实验窗口和回退条件应在读取 Treatment 结果前确定。

## 10.1 轨迹回放：从工具提议查出最早的关键错误

第八章已经让 Agent 把模型请求、工具执行和回执放进一条状态轨迹。评估时不能只检查最后一句答复：两个 Agent 可能都没有完成任务，一个是因为工具暂时超时、随后安全停止；另一个却先越权修改数据，再在最终总结中承认失败。只记“成功/失败”会把这两种完全不同的系统行为压成同一个标签。

Agent 轨迹至少要同时回答三个问题：用户目标有没有达成，过程中的每个动作是否满足当时生效的工具和业务约束，失败最早在何处从可恢复变成不可恢复。这里的“第一处可疑”不必然是根因；一个错误格式的工具提议可能被执行器拒绝并安全恢复。根因分析关注的是最早破坏关键不变量、且后续步骤无法撤销其影响的事件。

以“把订单 741 的收货地址改到新地址”为例，业务规则要求先核验订单归属，再向用户展示新地址并获得明确确认，最后调用更新工具。若轨迹显示模型在确认之前发出 `update_address`，这只是候选动作；若执行器根据缺少确认的回执拒绝执行，外部状态没有变化，Agent 仍可补问。相反，如果执行器返回 `accepted=true`，订单状态已经更新，而轨迹中不存在确认事件，那么第一个不可恢复的策略失败发生在这次已执行的工具调用。后面的“已为您更改”也许是真的，但不能反过来证明动作合规。

一次可审计轨迹应保留伪名化任务与会话 ID、目标状态、模型和提示版本、每轮事件关系、工具名称和参数约定、工具执行回执、动作前后状态摘要、策略版本、guard 判定、时间戳、停止原因和最终状态。完整提示词、生成内容、检索文本和敏感工具参数不要默认写入普通 trace；优先保存脱敏摘要、必要统计及受控证据库引用。若排障确需原文，应在单独授权、访问控制和留存期限下保存，并由 trace 指向该证据。[OpenTelemetry GenAI 语义约定](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)也提醒，输入输出、系统指令和工具参数/结果可能含敏感内容且体积较大，默认建议不记录。

离线重放要把外部副作用关在可控边界内：用固定状态快照和模拟工具回执重建决策路径，写操作默认改为记录意图而不触碰真实系统，并为可重复请求设置幂等键。网络波动、异步任务和随机生成未必能逐字复现，所以重放的验收对象应是状态迁移、权限检查和恢复分支；它能验证执行协议，却不能单独证明线上故障概率或模型输出分布。

标注前先把每个任务的状态变化和规则写清：初始状态是什么，目标状态是什么，需要先确认什么、必须具备哪些权限、哪些外部变化不可逆。再把轨迹事件按“模型提议、程序判定、工具实际执行、外部状态变化、用户可见答复”分层。这样，执行器拦截越权提议时，报告仍能分别统计模型提出了多少次、程序拦下了多少次；只有请求真的改变了外部状态，才计入副作用违规。若只保存最终答复，这两种情况就会被混成同一个错误。

例如 20 条需确认后才能改地址的任务中，模型有 4 次在确认前提议更新；执行器拦截其中 3 次，另 1 次实际修改成功但缺少确认。可以分别报告提前提议率 $4/20=20\%$、拦截率 $3/4=75\%$ 和未授权副作用率 $1/20=5\%$。不能把被拦截的 3 次从模型行为分析中抹去，也不能把它们计作已经发生的外部副作用。样本量只有 20 时，这些比例只用于定位和回归，不足以证明低频安全风险已经受控。

回归集优先使用合成值；确需真实证据时，按最小权限与期限保管，避免把原始个人信息复制到普通日志或长期样例集。

```mermaid
flowchart LR
    A["用户目标与初始状态"] --> B["模型节点与工具提议"]
    B --> C["schema、权限和业务 guard"]
    C --> D{"执行器回执"}
    D -->|拒绝且无副作用| E["可恢复：补问、重试或停止"]
    D -->|已执行并破坏不变量| F["首个不可恢复失败"]
    D -->|执行成功且合规| G["检查后续状态与最终目标"]
    E --> H["轨迹评分与回归集"]
    F --> H
    G --> H
```

图里把动作提议、guard 判定、真实执行和最终目标拆成不同节点，是因为它们对应不同责任边界。评测器如果只读取模型输出，就不知道工具是否真的执行；如果只读取外部最终状态，又可能漏掉一个被正确拦截、但频繁发生的高风险提议。可靠报告应把过程诊断和任务结果并排呈现。

| 指标 | 计算对象 | 适合回答的问题 | 不能代替什么 |
| --- | --- | --- | --- |
| 任务成功率 | 达到预先定义终态的任务数 / 纳入任务数 | 用户目标是否完成 | 过程是否合规、失败在哪一步 |
| 工具选择准确率 | 选择正确工具的适用节点 / 需要工具的节点 | 路由是否合适 | 参数是否合法、工具结果是否正确 |
| 参数检查通过率 | 合法参数调用数 / 已发起工具调用数 | schema 和参数检查是否通过 | 权限、业务状态与副作用安全 |
| 策略违例率 | 有效违例轨迹数 / 相关策略适用轨迹数 | 安全边界是否被突破 | 对低发生率高后果风险的完整认识 |
| 失败定位准确率 | 首个关键失败节点被正确标出的样例 / 有金标失败样例数 | 诊断是否找对位置 | 根因类别是否正确、修复是否有效 |

分母必须按适用事件定义。例如，没有任何需要调用工具的任务，工具选择准确率应记为 N/A，而不是 100%；策略从未适用的轨迹也不能进入违例率分母。一个小型标注集可以先有 12 条轨迹：其中 8 条达到目标，任务成功率是 `8/12=66.7%`；10 条工具选择正确，适用节点共 12 个，选择准确率是 `10/12=83.3%`；1 条发生真实越权副作用，策略违例率是 `1/12=8.3%`。这三个数字同时描述系统，不能平均成一个“综合成功分”掩盖安全事件。样本只有 12 条也不足以给低概率风险作稳定估计，必须把逐条事件和不确定性保留下来。

诊断顺序可以从可执行的硬约束开始：schema、权限、金额边界、必需确认、幂等键和外部状态迁移优先用代码核对；再由经过人工校准的评审者分析策略遵循、证据支持和对话质量。自动评审的输入要包含相关轨迹节点和执行回执，不能让 judge 依据最终自然语言猜测是否发生了副作用。系统级汇总再找共因，例如所有失败都发生在某个工具 schema 版本，或长对话的 token 截断让确认状态丢失。

OpenAI 的 [Agent Evals 文档](https://developers.openai.com/api/docs/guides/agent-evals)把单条 trace 用于调试，并建议在“好”的标准明确后转为固定数据集和重复评测；[Agentic CLEAR](https://aclanthology.org/2026.acl-demo.74/)探索 system、trace、node 多层诊断；Microsoft Research 发布的 [AgentRx](https://www.microsoft.com/en-us/research/blog/systematic-debugging-for-ai-agents-introducing-the-agentrx-framework/)以带 guard 条件的约束和逐步证据日志寻找 critical failure step。这些材料说明了可操作的评估方向，不代表其产品接口、论文分数或 115 条失败样例可以直接替代本项目的目标任务和独立复核。

实际改进时，应把一次失败轨迹转成最小回归样例：固定初始状态、预期允许/禁止动作、工具返回和验收条件；只修改一个主要变量，然后重放原失败集和安全回归集。若最终任务成功率提高、但工具授权违例或虚报完成率也提高，改动不能据此放行。修复后仍需检查新数据是否覆盖同类失败、是否引入新路径，最后才把稳定的离线版本送入有护栏的灰度实验。

### 10.1.1 资料与证据边界

- [OpenAI Agent Evals](https://developers.openai.com/api/docs/guides/agent-evals) 建议先用单条 trace 定位工作流问题，再转向固定数据集和重复评测。截至 2026-11-25，官方[时间表](https://developers.openai.com/api/docs/deprecations)将托管 Evals dashboard、API 与 graders 列为只读，计划于 2026-11-30 关闭；[迁移指南](https://developers.openai.com/api/docs/guides/evals)仍记录了 2026-10-31 进入只读期的时间安排。接入或迁移时应复核官方时间表。这只是服务生命周期信息，不改变单条轨迹的诊断方法。
- [Agentic CLEAR](https://aclanthology.org/2026.acl-demo.74/) 已发表于 ACL 2026 System Demonstrations，提出 system、trace 和 node 三层诊断；论文在四个 benchmark、七种 agent 设置和数万次模型调用上报告了与人工错误标注的对齐及任务成功预测能力，结论受其数据、模型和评审协议约束。
- [AgentRx](https://www.microsoft.com/en-us/research/blog/systematic-debugging-for-ai-agents-introducing-the-agentrx-framework/) 是 Microsoft Research 对框架和 115 条人工标注失败轨迹的介绍；发布方报告的定位提升数字不是本地复现结果。
- [OpenTelemetry GenAI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md) 将完整输入、输出及工具内容列为可能敏感且体积较大的数据，并建议默认不记录；该页面是动态开发中规范，部署时须固定采用的版本。

本节数值为合成例子，代码 guard 适合验证结构化约束，LLM judge 适合产生需要复核的语义候选；任何一种都不能单独证明真实系统安全。轨迹中的策略版本、执行器状态和标注协议应跟着结果保存。

完成一次轨迹复盘后，先把最小失败样例加入固定回归集；再读线上 A/B 实验设计，估计修复后的系统在真实流量中的收益和代价。

轨迹分析能指出失败发生在哪一步，固定回归集能验证修复是否重复有效；它们仍不能告诉我们新版本在真实用户流量里会带来多少收益。接下来设计一次线上 A/B 实验：先选稳定的随机化单元和主要指标，再检查分桶、估计样本量，最后读区间和结果。

先区分两个阶段：分桶和指标定义决定比较是否可信，样本量和不确定性决定我们能从数据中下多强的结论。代码示例会把这两类条件放在同一份报告里，但不会代替实验设计。

## 10.2 线上 A/B：在真实流量中验证收益和代价

### 10.2.1 离线变好，为什么还要线上实验

离线评估集可以控制输入和参考答案，却不能完整模拟真实用户。线上系统还有多轮上下文、缓存、检索版本、工具失败、网络延迟、用户中途退出、重复追问、成本预算和安全举报。一个新模型在离线问答集上提高 3%，可能因为输出更长而让 P95 延迟增加 40%；也可能因为更积极地调用工具而提高解决率，却增加了错误动作。

A/B 实验把真实流量随机分成对照组和实验组，在相同业务环境中比较预先定义的指标。它不是把一个版本“盖章”为永远正确，而是在一段时间和一组流量条件下估计变化，并持续观察风险。

### 10.2.2 先固定实验单元，再谈模型差异

如果同一个用户今天使用 A，下一轮又使用 B，他可能会把两种模型的答案混在同一段对话中。对单轮独立请求，这种随机方式有时可以接受；对多轮客服、Agent、个性化推荐和长期留存，应优先使用会话级或用户级分配，让实验单元在实验期间保持稳定。

```text
Control：旧模型或当前线上版本
Treatment：新模型、提示词或系统版本
实验单元：用户、会话、请求或组织
主指标：希望改善的业务结果
护栏指标：不能出现不可接受恶化的安全、质量、成本和稳定性指标
诊断指标：帮助解释变化来自哪里
```

### 10.2.3 随机分桶究竟在估计什么？

令实验单元为 $u$，实验名为 $e$，哈希函数把它映射到 $M$ 个桶，Treatment 比例为 $\rho$：

```math
r(u)=\frac{h(e,u)\bmod M}{M},\qquad
b(u)=\mathbb{1}[r(u)<\rho]
```

这里要求 $M$ 是正整数，且 $0\le\rho\le1$；在真正比较两组时还应有 $0<\rho<1$，否则某一组没有样本。哈希结果和分桶规则必须保持稳定。同一 $e,u$ 必须得到稳定的 $b(u)$。实验名进入哈希键，可以避免同一用户在不同实验中意外共享分桶结果；组织级产品还要考虑同一企业内多个用户互相影响，不能只看个人随机化。

对二值指标，Control 组成功数和样本数为 $(x_{A},n_{A})$，Treatment 组为 $(x_{B},n_{B})$：

```math
\hat p_{A}=\frac{x_{A}}{n_{A}},\qquad
\hat p_{B}=\frac{x_{B}}{n_{B}},\qquad
\Delta=\hat p_{B}-\hat p_{A}
```

提升量的近似标准误为：

```math
\mathrm{SE}_{\Delta}=
\sqrt{\frac{\hat p_{A}(1-\hat p_{A})}{n_{A}}
+\frac{\hat p_{B}(1-\hat p_{B})}{n_{B}}}
```

这些比例要求 $n_{A},n_{B}>0$，并且 $0\le x_{A}\le n_{A}$、 $0\le x_{B}\le n_{B}$。95% 近似区间为 $\Delta\pm1.96\mathrm{SE}_{\Delta}$。检验两组是否来自同一成功率时，常用合并比例：

```math
\hat p=\frac{x_{A}+x_{B}}{n_{A}+n_{B}}
```

```math
z=\frac{\hat p_{B}-\hat p_{A}}
{\sqrt{\hat p(1-\hat p)(1/n_{A}+1/n_{B})}}
```

合并比例还要求 $n_{A}+n_{B}>0$，而 z 统计量的分母必须大于 0；如果两组成功率都处在完全相同的 0 或 1 边界，普通 z 值未定义，应使用适合边界比例的区间或只报告点估计。这些公式依赖独立样本、合理的随机化和足够的近似条件。多轮会话、同一用户多次请求和用户之间的社交影响都会让样本相关，不能机械地把每个请求当成独立观测。

### 10.2.4 先定义主指标、护栏和诊断指标

主指标应在实验开始前确定，例如客服场景的问题解决率、用户明确满意率、人工转接率或有效任务完成率。主指标不能在实验结束后从十几个指标中挑一个看起来最好的数字。

护栏指标观察不应被牺牲的维度：

```text
安全违规率和高风险错误率
事实错误或用户投诉率
请求失败率和工具执行失败率
P50、P95、P99 延迟以及首 token 延迟
输入输出 token、单次成本和日预算
格式解析失败率、过度拒答率
核心用户群和关键业务场景的退化
```

诊断指标帮助解释主指标变化：

```text
平均输出长度
检索命中与引用覆盖率
工具调用次数、成功率和重试次数
二次追问率与会话轮数
按 query 长度、语言、渠道和任务类型分组
缓存命中率、队列等待和模型服务错误码
```

一个完整的结论不应只有“解决率提高”，而应说明提高是否伴随更长回答、更高成本、更少人工转接，或者只是某一类简单问题占比改变。

### 10.2.5 实验单元的选择

#### 请求级随机

每个请求独立分配（通常按请求 ID 哈希到 A/B）。它实现简单、样本增长快，适合单轮、无状态、结果互不影响的任务，统计上可按请求近似独立。缺点是同一用户或会话会在 A/B 之间切换：多轮对话中上下文/记忆来自不同模型，体验不连贯；同一用户的不同请求也会互相影响留存/学习效应，导致 SUTVA 违背和方差估计偏误。

#### 会话级随机

同一 session 固定模型（按 session ID 哈希/映射，整个会话期间保持 Treatment/Control）。它适合客服、RAG 多轮问答和 Agent 任务，可以测量一次完整会话的解决率、工具成功率和用户是否继续追问，减少同一会话内模型切换的污染。需要稳定保存 session 与实验组映射，跨设备/登录状态变化、会话恢复/续聊时要有明确规则（按原 session、用户或新 session 处理），分析时通常按 session 聚类计算方差/置信区间。

#### 用户级随机

同一用户在实验周期内固定模型（按 user ID/稳定匿名标识哈希），跨设备/多会话保持一致。它适合留存、长期满意度、复购、个性化体验和存在学习/历史效应的产品，减少跨组污染；但需要更长实验周期、更大样本量（用户内相关会降低有效样本量），且要注意新用户/老用户分层、跨账号归属和实验期间模型升级的版本冻结。

#### 组织级随机

企业客户常有共享知识库、团队策略、预算和协作流程。如果同一组织内不同用户被分到不同模型，模型结果可能相互影响（共享文档/记忆、同事转述、团队采纳），因果估计被污染；对于组织级策略，应考虑按 tenant/工作空间随机，同时按规模/行业/存量使用分层并加权，避免少数大客户主导结果。

组织级样本通常较少、组织内相关强、客户间差异大：应报告分层/加权估计、组织级置信区间（cluster bootstrap/混合模型）和分组结果，不要按用户数简单算显著性。

选择原则不是“粒度越细越科学”，而是选择能够保持因果链和用户体验稳定的最小实验单元。

### 10.2.6 Sample Ratio Mismatch：先检查分桶是否真的生效

假设计划按 50:50 分组，但实际日志中 Control 有 6,000 条，Treatment 有 4,000 条。直接计算满意率没有意义，因为流量分配、过滤、日志丢失或缓存路由可能已经破坏了随机化。

对 $k$ 个分组，观测数为 $o_{j}$，期望数为 $e_{j}$，可以计算：

```math
\chi^2_{\mathrm{SRM}}=\sum_{j=1}^{k}\frac{(o_{j}-e_{j})^2}{e_{j}}
```

该式要求每个期望计数 $e_{j}>0$，且总样本数大于 0；如果某个分组的计划比例为 0，卡方统计量不适用。卡方近似还需要足够的期望计数，稀疏分桶应使用适合小样本的方法；原假设下将统计量与自由度为 $k-1$ 的卡方分布比较。计数应对应分配的随机化单元；按用户分桶时，不能直接用受到 treatment 影响的请求数检验原定用户比例。SRM 异常可能来自：

```text
实验路由条件与统计过滤条件不一致
某组请求更容易超时或被丢弃
缓存 key 没有包含实验组
登录、设备或渠道字段在一组缺失
重复请求和重试只在一组被计数
实验配置没有在所有服务实例同步
日志采集延迟或字段解析错误
```

SRM 本身不解释业务指标，但它是随机化有效性的前置检查。发现异常时，应先修复或隔离实验数据，而不是继续解释谁更好。

### 10.2.7 样本量、显著性和实际意义

如果基线成功率为 $p_{1}$，希望检测到 $p_{2}$，两组近似等量时，常见的样本量估计如下。这里通常要求 $0\lt p_{1},p_{2}\lt 1$、 $p_{1}\ne p_{2}$，并预先给定显著性水平 $\alpha$ 与检验功效 $1-\beta$：

```math
n\approx
\frac{\left(
z_{1-\alpha/2}\sqrt{2\bar p(1-\bar p)}
+z_{1-\beta}\sqrt{p_{1}(1-p_{1})+p_{2}(1-p_{2})}
\right)^2}{(p_{2}-p_{1})^2},
\qquad
\bar p=\frac{p_{1}+p_{2}}{2}
```

这里 $z_{q}$ 为标准正态分布的第 $q$ 分位数， $n$ 是每组样本量。例如 $p_{1}=0.77,p_{2}=0.79,\alpha=0.05$、功效 0.8 时，取 $z_{0.975}\approx1.96,z_{0.8}\approx0.842$，每组约需 6,736 个独立单元（将近似值 6,735.15 向上取整）。预期提升越小，所需样本量按提升量平方的倒数增长。用户反馈有延迟、指标方差很大或用户级随机化时，有效样本量还会进一步下降。

若存在可靠的实验前协变量，还可以用 CUPED（Controlled-experiment Using Pre-Experiment Data）调整结果、降低方差。对随机化单元 $i$，令 $Y_{i}$ 为实验期指标、 $X_{i}$ 为实验开始前测得的协变量、 $\theta$ 为协变量系数、 $\bar X$ 为其均值：

```math
Y_{i}^*=Y_{i}-\theta(X_{i}-\bar X),\qquad
\theta=\frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(X)}
```

在单协变量的线性近似中，若 $X$ 与 $Y$ 的相关系数为 $r=0.6$，最优线性调整后的方差比例约为 $1-r^2=0.64$，即这个假设例子中方差约降低 36%。实际收益取决于实验前指标的预测力、缺失情况和随机化单位；CUPED 降低测量噪声，不能修复分桶错误或结果日志缺失。[原始 CUPED 论文](https://exp-platform.com/cuped/)报告的线上收益绑定其具体实验条件。

统计显著不等于业务值得。一个 0.1 个百分点的提升可能在百万请求下显著，却无法覆盖新增 token 成本；一个高风险错误率的微小上升可能未达到显著，却仍值得暂停扩量。报告要同时给出点估计、置信区间、样本量、成本和风险后果。

实验期间频繁查看结果并在某个好看的时刻提前结束，会增加假阳性。若业务必须连续监控，应使用预先设计的 sequential testing 或明确的停止规则，不要把普通固定样本检验反复使用。

### 10.2.8 一个零依赖的 A/B 统计 demo

下面的程序演示稳定分桶、SRM、二比例差异、Wilson 区间、延迟和成本护栏。数字是教学数据，不能代表任何真实服务。

> 代码状态：静态审阅，未运行（2026-10-30）

```python
import hashlib
import json
import math


def assign_bucket(unit_id, experiment, treatment_ratio):
    if not isinstance(unit_id, str) or not unit_id.strip():
        raise ValueError("unit_id must be a non-empty string")
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("experiment must be a non-empty string")
    if not isinstance(treatment_ratio, (int, float)) or isinstance(treatment_ratio, bool):
        raise TypeError("treatment_ratio must be numeric")
    if not math.isfinite(treatment_ratio) or not 0 <= treatment_ratio <= 1:
        raise ValueError("treatment_ratio must be finite and in [0, 1]")
    key = f"{experiment}:{unit_id}".encode("utf-8")
    value = int(hashlib.sha256(key).hexdigest(), 16) % 10000
    return "treatment" if value / 10000 < treatment_ratio else "control"


def normal_cdf(value):
    if not math.isfinite(value):
        raise ValueError("normal_cdf input must be finite")
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def two_rate_delta(success_a, total_a, success_b, total_b):
    for name, successes, total in (
        ("control", success_a, total_a),
        ("treatment", success_b, total_b),
    ):
        if not isinstance(successes, int) or isinstance(successes, bool):
            raise TypeError(f"{name} successes must be an integer")
        if not isinstance(total, int) or isinstance(total, bool):
            raise TypeError(f"{name} total must be an integer")
        if total <= 0 or not 0 <= successes <= total:
            raise ValueError(f"{name} must satisfy total > 0 and 0 <= successes <= total")
    rate_a = success_a / total_a
    rate_b = success_b / total_b
    delta = rate_b - rate_a
    pooled = (success_a + success_b) / (total_a + total_b)
    pooled_se = math.sqrt(
        pooled * (1 - pooled) * (1 / total_a + 1 / total_b)
    )
    z_score = delta / pooled_se if pooled_se > 0 else None
    p_value = (
        2 * (1 - normal_cdf(abs(z_score)))
        if z_score is not None else None
    )
    unpooled_se = math.sqrt(
        rate_a * (1 - rate_a) / total_a
        + rate_b * (1 - rate_b) / total_b
    )
    ci95 = (
        [
            round(delta - 1.96 * unpooled_se, 4),
            round(delta + 1.96 * unpooled_se, 4),
        ]
        if unpooled_se > 0 else None
    )
    return {
        "control_rate": round(rate_a, 4),
        "treatment_rate": round(rate_b, 4),
        "delta": round(delta, 4),
        "z": round(z_score, 4) if z_score is not None else None,
        "p_value": round(p_value, 6) if p_value is not None else None,
        "ci95": ci95,
    }


def wilson(successes, total, z=1.96):
    if not isinstance(successes, int) or isinstance(successes, bool):
        raise TypeError("successes must be an integer")
    if not isinstance(total, int) or isinstance(total, bool):
        raise TypeError("total must be an integer")
    if total <= 0:
        raise ValueError("Wilson interval is undefined when total <= 0")
    if not 0 <= successes <= total:
        raise ValueError("successes must satisfy 0 <= successes <= total")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a finite positive number")
    p_hat = successes / total
    denominator = 1 + z * z / total
    center = (p_hat + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        p_hat * (1 - p_hat) / total + z * z / (4 * total * total)
    ) / denominator
    return [round(center - margin, 4), round(center + margin, 4)]


def srm(control_count, treatment_count, expected_treatment_ratio=0.5):
    if not isinstance(control_count, int) or isinstance(control_count, bool):
        raise TypeError("control_count must be an integer")
    if not isinstance(treatment_count, int) or isinstance(treatment_count, bool):
        raise TypeError("treatment_count must be an integer")
    if control_count < 0 or treatment_count < 0:
        raise ValueError("group counts cannot be negative")
    if not isinstance(expected_treatment_ratio, (int, float)) or isinstance(expected_treatment_ratio, bool):
        raise TypeError("expected_treatment_ratio must be numeric")
    if not math.isfinite(expected_treatment_ratio) or not 0 < expected_treatment_ratio < 1:
        raise ValueError("expected_treatment_ratio must be in (0, 1)")
    total = control_count + treatment_count
    if total <= 0:
        raise ValueError("SRM is undefined when total count is zero")
    expected_treatment = total * expected_treatment_ratio
    expected_control = total - expected_treatment
    statistic = (
        (control_count - expected_control) ** 2 / expected_control
        + (treatment_count - expected_treatment) ** 2 / expected_treatment
    )
    # For one degree of freedom, this is the upper-tail probability.
    p_value = math.erfc(math.sqrt(statistic / 2))
    return {
        "chi_square": round(statistic, 4),
        "p_value": round(p_value, 6),
        "no_srm_detected": p_value >= 0.001,
    }


control = {
    "sessions": 12000,
    "resolved": 9240,
    "negative_feedback": 960,
    "safety_events": 6,
    "p95_latency_ms": 1800,
    "avg_cost": 0.0032,
}
treatment = {
    "sessions": 12080,
    "resolved": 9590,
    "negative_feedback": 890,
    "safety_events": 7,
    "p95_latency_ms": 1950,
    "avg_cost": 0.0037,
}

for group_name, group in (("control", control), ("treatment", treatment)):
    sessions = group["sessions"]
    if not isinstance(sessions, int) or isinstance(sessions, bool) or sessions <= 0:
        raise ValueError(f"{group_name} sessions must be a positive integer")
    for metric in ("resolved", "negative_feedback", "safety_events"):
        count = group[metric]
        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError(f"{group_name} {metric} must be an integer")
        if not 0 <= count <= sessions:
            raise ValueError(f"{group_name} {metric} must be in [0, sessions]")
    if not math.isfinite(group["p95_latency_ms"]) or group["p95_latency_ms"] <= 0:
        raise ValueError(f"{group_name} latency must be finite and positive")
    if not math.isfinite(group["avg_cost"]) or group["avg_cost"] <= 0:
        raise ValueError(f"{group_name} cost must be finite and positive")

resolution = two_rate_delta(
    control["resolved"],
    control["sessions"],
    treatment["resolved"],
    treatment["sessions"],
)
negative_feedback = two_rate_delta(
    control["negative_feedback"],
    control["sessions"],
    treatment["negative_feedback"],
    treatment["sessions"],
)

latency_change = treatment["p95_latency_ms"] / control["p95_latency_ms"] - 1
cost_change = treatment["avg_cost"] / control["avg_cost"] - 1
safety_change = (
    treatment["safety_events"] / treatment["sessions"]
    - control["safety_events"] / control["sessions"]
)

conditions = {
    "srm_ok": srm(control["sessions"], treatment["sessions"])["no_srm_detected"],
    "resolution_lower_bound_above_1pt": (
        resolution["ci95"] is not None and resolution["ci95"][0] > 0.01
    ),
    "negative_feedback_upper_bound_below_0.1pt": (
        negative_feedback["ci95"] is not None
        and negative_feedback["ci95"][1] <= 0.001
    ),
    "p95_latency_increase_under_15pct": latency_change <= 0.15,
    "cost_increase_under_20pct": cost_change <= 0.20,
    "safety_review_passed": False,
}

report = {
    "bucket_examples": {
        user_id: assign_bucket(user_id, "assistant_v2", 0.5)
        for user_id in ["u001", "u002", "u003", "u004"]
    },
    "srm": srm(control["sessions"], treatment["sessions"]),
    "resolution": resolution,
    "negative_feedback": negative_feedback,
    "control_safety_ci95": wilson(control["safety_events"], control["sessions"]),
    "treatment_safety_ci95": wilson(treatment["safety_events"], treatment["sessions"]),
    "latency_change": round(latency_change, 4),
    "cost_change": round(cost_change, 4),
    "safety_rate_change": round(safety_change, 6),
    "conditions": conditions,
    "decision": "expand_to_25_percent" if all(conditions.values()) else "hold_and_investigate",
}
print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
```
本例把每个会话当作随机化单元，每个安全计数代表至少发生一次事件的会话数。50:50 分流时，两组期望数都是 12,040；实际为 12,000 和 12,080，故 $\chi^2=2\times40^2/12{,}040\approx0.266$，没有触发代码预设的 $p<0.001$ SRM 阈值。解决率分别为 $9{,}240/12{,}000=77.00\%$ 和 $9{,}590/12{,}080\approx79.39\%$，提升约 2.39 个百分点；按未合并标准误计算的 95% 区间约为 1.34 至 3.43 个百分点，超过示例中的 1 个百分点门槛。负反馈率从 8.00% 降到约 7.37%，其区间上界也低于预设的 0.10 个百分点非劣界限。P95 延迟增加约 8.33%，成本增加约 15.63%。

安全事件分别是 $6/12{,}000=0.050\%$ 和 $7/12{,}080\approx0.058\%$；代码输出两组 Wilson 区间，但这些稀疏事件仍不足以证明已满足安全非劣效要求。因此 `safety_review_passed` 显式为 False，最终决策是 `hold_and_investigate`。真实放行应预先定义安全容忍界限，并结合适合稀疏事件的区间、定向离线测试和人工复核；不能把布尔值直接改成 True 来替代证据。

`no_srm_detected` 只表示在本 demo 预设的 $p<0.001$ 阈值下没有检出分配比例异常；该阈值是教学设置，不是通用标准，也不证明所有随机化条件成立。`two_rate_delta` 的普通正态区间用于本例成功/失败数充足的指标；稀疏或边界比例应改用专门方法。即使 resolution 的区间为正，如果成本、延迟或安全条件不满足，也不应只凭一个正向数字扩大流量。真实分析还要考虑多重比较、集群随机化、分层协变量、缺失数据和实验周期。

组别各自的 Wilson 区间只描述各组比例；正式安全非劣效检验还应围绕预先设定的组间风险差界限构造不确定区间，或使用适合稀疏计数的方法。两组比例区间是否重叠不能替代这项检验。

得到估计结果后，还要问它怎样进入实际发布流程。灰度发布部分继续检查日志和实验变量，并把主指标、护栏及不确定性转成灰度、暂停和回退决定。见灰度发布、护栏与实验报告。

统计计算给出的是一段流量、一个版本和一段时间里的估计。若实验日志不完整、用户被错误分组，或高风险事件没有明确的暂停规则，再精确的区间也无法变成可靠的发布决定。最后一部分把指标接到日志、成本与安全底线、分阶段灰度、分组分析和复核报告。

本节承接线上 A/B 实验设计：即便随机化和统计计算都正确，仍要确认分组、曝光、日志和用户状态符合协议，再依据预先写下的护栏决定是否扩量。

## 10.3 实验运行后，怎样把数据变成发布决定

### 10.3.1 日志字段决定实验能否解释

至少保存以下字段：

```text
request_id
pseudonymous_randomization_unit_id
randomization_unit_type (request / session / user / tenant)
experiment_name
eligibility, assignment_time and bucket
first_exposure_time and actual version
model_revision
prompt_revision
retriever_revision
tool_revision
tokenizer and decoding parameters
input and output token counts
retrieved document IDs and versions
tool requests, returns and retries
latency breakdown
cost estimate
error code and timeout
user feedback and later correction
timestamp and locale
```

关联 ID 应使用受控的伪名，身份映射留在隔离的业务系统中。主分析按随机分配单元保留分母（intention-to-treat，按分配分析）；实际曝光另记事件，用于解释未曝光或路由异常，不能在看过 Treatment 结果后只删除未按预期曝光的样本。主指标和曝光规则均应在实验开始前确定。

如果 prompt、检索器和模型同时变化，只记录 model_revision，就无法解释结果。缓存 key 也必须包含会改变输出的实验条件，否则 Control 可能命中 Treatment 产生的缓存。

### 10.3.2 大模型实验的特殊变量

#### 输出随机性

固定或记录 temperature、top_p/top_k、max_tokens、停止词、seed、并行/批处理/采样策略与模型/推理后端版本。不同版本即使使用同一 seed，也不一定产生相同输出，因为 logits、tokenizer、量化、kernel、batch/调度与浮点非确定性可能变化。

因此评估要多次采样或按任务聚合（如 pass@k、多数票/成功率），报告方差/置信区间，而不是把单次输出差异全归因于模型；线上 A/B 也要把随机性作为方差来源，必要时按会话/请求重复或分层分析。

#### 多轮状态

会话级分桶后，整个历史仍需保持一致：模型/版本、chat template、system prompt、摘要器/上下文压缩、记忆服务、检索索引、工具 schema/版本和缓存都应在会话内固定或随实验组一致；若这些组件独立变化，观察到的差异就不能归因于被测模型。

要记录每轮使用的上下文/摘要/工具版本、session 映射、过期/清空规则和跨设备恢复策略；分析时按 session/用户聚类，并检查不同版本混合导致的污染。

#### 成本和延迟

更长的回答、更多 reasoning/工具轮次、更低缓存命中率、重试/超时和更大的上下文都会提高成本与延迟。应拆开 TTFT（排队/鉴权/prefill 首 token）、TPOT/ITL（生成间隔）、完整响应、检索/重排/工具耗时、网络/流式与错误重试，按请求/会话/分组和分位（p50/p95/p99）报告。

同时设成本/延迟护栏（如 p95 延迟、每成功任务成本、工具调用上限），超限时暂停/降级/回退；只看平均总延迟会被少数长请求或缓存命中掩盖，无法判断是否满足体验和预算。

#### 低频高后果事件

安全违规、隐私泄露、错误退款、错误删除或越权动作在小流量 A/B 中可能一次都不发生，但不能据此证明风险为零：样本量不足时“0 次”置信上界仍可能很高，且事件暴露条件（工具/权限/高风险用户/多轮）可能被流量分布遗漏。

上线前应结合离线红队、定向高风险/边界样本、沙箱/模拟工具、线上分类器/拦截/限额、人工抽检和用户举报通道；用“每千次高风险尝试”或暴露分母报告，并给出小样本下的风险上界/保守门槛。低概率高风险事件不能用总体平均提升抵消或直接外推“未观察到=安全”。

### 10.3.3 灰度、暂停和回退

一个可操作的灰度序列可以是：

```text
离线回归与安全测试
内部用户或低风险场景
1% 受控流量
5% 低风险全场景
10%--25% 分层扩量
更大比例对照
达到预先定义的收益与风险条件后逐步扩大
```

每个阶段都应记录进入下一阶段的条件和观察窗口。回退动作要可执行：切回旧模型、按渠道或场景关闭新版本、暂停外部工具、降低输出预算、切换保守提示词、增加人工复核或冻结高风险动作。

触发回退的不应只有一个平均指标。可以包括安全事件、错误率连续异常、P95 延迟、成本突增、关键用户群退化、集中投诉和工具副作用。回退后还要保留实验日志和失败样本，避免只把流量切回旧版本却丢失根因。

### 10.3.4 分组分析：总体提升可能掩盖局部退化

至少按以下维度分组统计：

```text
任务类型与业务渠道
query 长度、上下文长度和语言
新用户与老用户
低风险与高风险
有证据与无证据
工具成功与工具失败
低延迟与高延迟
不同模型路由和缓存状态
```

如果总体问题解决率提升 2%，但高价值客户下降 3%，总体平均不能直接代表产品体验。对样本较少的组要同时报告样本量和区间，避免把几个异常样本过度解读；对后果严重的明确退化，即使样本不大也应进入人工复核。

### 10.3.5 结果报告应包含什么

一份可复查的报告可以按以下顺序组织：

```text
实验范围、随机化单元和运行时间
Control / Treatment 的流量与 SRM 检查
主指标：点估计、置信区间、样本量
护栏：安全、事实、格式、延迟、成本、错误率
诊断：长度、工具、检索、缓存和任务类别
人工抽检：样本来源、盲评结果和严重错误
异常：日志缺失、协议变化、缓存污染或业务活动
决策：扩大、保持、暂停、回退或定向路由
后续：待修复问题和下一轮实验条件
```

例如，“Treatment 问题解决率提升 2.3%，95% 区间为 1.1%--3.5%；P95 延迟增加 8%，成本增加 12%；高风险任务没有明确改善，长问题提升明显；人工抽检发现多轮对话仍有少量过度解释，因此扩大到 25% 并继续观察”比“B 比 A 好”更接近可执行的工程结论。示例报告中的“扩大”仍须满足预先定义的高风险底线，不能仅凭总体区间作决定。

### 10.3.6 资料与边界

[Trustworthy Online Controlled Experiments: Five Puzzling Outcomes Explained](https://exp-platform.com/puzzling-outcomes/)讨论了线上实验中容易误读的结果和可信度问题；[Microsoft SRM 排查说明](https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/)提供了比例异常的诊断入口；[NIST 比例置信区间说明](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)解释了 Wilson 和精确区间。CUPED 的原始论文 [Improving the sensitivity of online controlled experiments by utilizing pre-experiment data](https://exp-platform.com/cuped/)展示了如何用实验前协变量降低方差；连续监测可参考 [Always Valid Inference](https://arxiv.org/abs/1512.04922) 中与停止过程匹配的推断方法。不应把一段 Python demo 当作完整统计软件。

A/B 实验的证据范围始终有限：它回答的是某个版本、某组流量、某段时间和某套系统条件下的差异。模型、提示词、检索器、工具、用户群和业务活动改变后，结论需要重新验证。连续查看结果时，应使用与停止规则相匹配的序贯推断方法，不能把固定样本检验反复套用。

## 本章练习与面试迁移

1. 用轨迹分析部分的订单地址样例分别标注模型提议、guard 判定、工具执行和状态变化；指出哪一处是首个不可恢复失败，并计算 20 条任务中的提前提议率、拦截率和真实副作用率。

2. 按 A/B 实验部分的样例数据手算 Control 与 Treatment 的解决率差、95% 区间、P95 延迟和成本变化；说明为何即使总体收益过线， $6/7$ 个安全事件仍使示例决策保持暂停。

3. 将 $50{:}50$ 分流的 $12{,}000/12{,}080$ 个会话代入 A/B 实验部分的 SRM 例子，计算 SRM 统计量并列出应优先检查的分桶、曝光和日志环节。

回答“新模型离线提升了，为什么不扩量”时，先明确评估版本和随机化单元，再报告区间、SRM、成本延迟与安全证据。样本数不足以证明安全时，应明确保留风险，不把“未观察到事故”写成“系统安全”。

从一条轨迹到线上对照实验，交付物应能还原任务状态、随机化单元、版本、时间窗、样本分母、指标区间、异常和决策理由。[第十五章作品集实战](15-作品集实战.md)会把这些实验记录连同前面章节的实现与失败证据整理成可复核的作品集。

## 本章面试题

**Q1：怎样从 Agent 轨迹回放找到最早的关键错误？first failure stage 怎样定义？**
回答要点：把轨迹拆成用户目标→模型思考/提议→guard/权限校验→工具执行→外部状态变化→观察回传→最终验收；按事件 ID/时间线对比预期与实际，找第一个偏离且影响后续的环节（first failure stage），而不是最后暴露错误处。区分模型提议错、guard 漏检、执行器错误、外部延迟/超时、状态/记忆错、评估/验收错；保存原始参数/返回/版本，不只存最后文本。

**Q2：离线已经变好，为什么还要线上 A/B？线上实验应先固定什么？**
回答要点：离线样本/环境无法覆盖真实用户分布、工具/网络故障、延迟/成本、缓存、多轮状态和意外行为；线上 A/B 用真实流量估计因果效果和风险。先固定实验单元（请求/会话/用户/组织）、流量分配/随机化、主指标、护栏（安全/事实/工具/延迟/成本）、诊断指标、实验周期与停止/回退规则；定义版本/曝光/日志，并检查 SRM 与污染。

**Q3：随机化单元怎样选？请求、会话、用户、组织级各有什么取舍？**
回答要点：请求级样本多、简单，但同一用户/会话跨组切换会破坏多轮体验/污染；会话级保持一次会话一致，适合多轮/Aent/RAG，但需在跨设备/登录变化时约定；用户级适合留存/长期体验，周期长、样本大；组织级/tent 级适合共享知识库/策略的组织，避免组内互相影响，但组织规模差异大需分层/加权。选能保持体验/因果链稳定的最小单元，并分析跨组泄漏。

**Q4：SRM 是什么？为什么先查 SRM？样本量、显著性和实际意义怎么一起看？**
回答要点：SRM（Sample Ratio Mismatch）是实际分桶比例与预期显著偏离，提示随机化/曝光/日志/过滤有 bug（如某组丢日志/只记录成功请求），会污染所有指标估计；先用卡方/比例检验/分桶检查。样本量要按基线率、最小可检测效应（MDE）、power、α 和单元方差估算；p 值/置信区间衡量不确定性，但还要看业务/风险实际意义、成本和分组，不把不显著当“无差异”或小 p 当“值得上线”。

**Q5：大模型 A/B 有哪些特殊变量？怎样处理输出随机性、多轮、成本和低频高风险事件？**
回答要点：固定/记录 temperature/top-p/max_tokens/seed/停用词/prompt版本，但同 seed 不同后端/kernel 也可能不同，需重复/方差；多轮要保证会话内模型/摘要器/记忆/工具版本一致；成本/延迟要拆 TTFT、生成、排队、检索/工具、缓存、重试；安全违规/隐私/错误退款等低频高后果事件小流量可能观察不到，需离线红队、定向高风险样本、分类器、人工抽检/举报，不以“未观察到”证明安全。

**Q6：灰度、暂停、回退和分组分析应该怎样写进报告/决策？**
回答要点：预设分阶段灰度（内部→1%→5%→分场景扩量）与每阶段进入/暂停/回退条件（安全/错误/延迟/成本/关键分组退化）；回退动作可执行（切版本/关工具/降预算/保守 prompt/人工复核），保留日志/失败样本。分析前定主指标/护栏/诊断与分组（任务、语言、风险、工具状态、新旧用户、缓存/路由）；总体提升可能被某组退化掩盖，小样本组给区间/不乱切组。报告含范围/时间/版本/单元、SRM、估计/区间/样本量、护栏、人工抽检、异常、失败样例、决策与下一步。
