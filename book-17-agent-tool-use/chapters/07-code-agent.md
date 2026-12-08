# 第七章：Code Agent

Code Agent 是 Agent 常见的落地形态之一。它能阅读仓库、理解任务、定位文件、生成代码补丁（patch）、运行测试、根据错误反馈继续调试，并最终给出可验证结果。

因为 Code Agent 能操作文件和命令，它必须遵守仓库边界、权限边界、最小修改原则和验证要求。评价它不能只看代码“看起来对不对”，还要看任务是否完成、测试覆盖了什么、改动是否聚焦、用户已有修改是否被保护，以及执行过程能否复查。

本章系统讲 Code Agent：仓库理解、代码定位、文件编辑、patch 生成、测试执行、调试闭环、最小修改原则、上下文管理、依赖变更、权限与沙箱、安全风险、评估指标，以及一个 0 依赖 Python demo，用来审计 toy Code Agent 轨迹。

本章用一个教学用合成任务贯穿：登录校验错误地接受空白密码。目标是拒绝空字符串和只含空格的输入，同时保留正常密码的既有校验逻辑。任务名、文件名、测试结果都是为了讲清工作过程而设定的，不代表真实项目或安全事件。

## 0. 本讲范围与资料

本章从真实仓库任务、终端操作与可验证 patch 展开，参考 SWE-bench、SWE-agent、Terminal-Bench，以及 OpenAI Codex CLI、Claude Code 等官方文档。第 7.24—7.25 节是选读案例：前者比较不同提供商的 API 状态合同，后者按来源条件拆解 Qwen 发布的长时程 kernel 优化轨迹。

本章采用以下口径：

1. Code Agent 是“代码仓库中的任务执行系统”，不是普通代码补全。
2. 可靠 Code Agent 必须同时具备仓库理解、文件定位、patch 编辑、命令执行、测试反馈、状态记忆、权限控制和 trace 审计。
3. Code Agent 的核心目标是用最小必要修改完成用户目标，并用测试、构建、类型检查、lint 或人工可审 diff 验证结果。
4. 高风险命令、依赖变更、锁文件变更、权限配置、用户未提交改动和敏感文件都必须受控。
5. 本章只讨论防御性工程设计、质量评估和教学 demo，不提供绕过沙箱、规避权限、破坏文件或执行高风险操作的方法。

## 7.1 Code Agent 是什么

工程师只收到一句话：“修复空密码被登录校验接受。”这句话说明了现象，却没有写清边界。Agent 需要先把它整理成一个能检查的任务约定：

| 要确认的内容 | 本例约定 |
| --- | --- |
| 目标行为 | 空字符串和只含空白字符的密码都应被拒绝 |
| 必须保留 | 正常的非空密码仍走项目原有校验流程 |
| 修改范围 | 登录校验实现及其回归测试 |
| 验收信号 | 新增的边界回归测试失败于旧实现、通过于补丁后；相关既有测试也通过 |
| 安全限制 | 使用虚构测试数据，不读取或输出真实凭据 |

Code Agent 是围绕代码任务执行的系统。它会把任务约定转成一连串仓库状态变化，而不是停在“给出一段看起来合理的代码”。一次任务通常会经过这些步骤：

~~~text
issue -> task_contract -> repository_observation -> patch -> verifier_feedback
      -> revised_patch -> reviewed_diff -> handoff
~~~

拿本例来说，Agent 先确认哪些输入必须拒绝，再查看登录校验所在文件、相关测试、运行测试的命令，以及工作区是否已有用户改动。它据此提出一份小补丁，运行能覆盖空字符串、全空白字符串和正常密码的检查，再阅读 diff（文件变化对比）并汇报结果。回归测试是用来确认修复行为以及既有正确行为没有再次被破坏的测试。`repository_observation` 指这些仓库观察；`verifier_feedback` 指测试、类型检查或构建等外部验证给出的真实结果。没有这些反馈，模型无法仅凭生成了代码就确认任务完成。

按时间记录下来的任务状态、动作和工具结果称为 trace（执行轨迹）；它让工程师能回看 Agent 看到了什么、为什么继续以及最后验证了什么。

交付结果也不只是源代码。工程师需要看到改了哪些文件、验证了哪些行为、哪些检查没有运行，以及还有什么风险或环境限制。

## 7.2 Code Agent 和代码补全的区别

先看同一个登录问题。普通代码补全通常根据光标附近的代码预测下一段内容：

~~~text
光标附近的校验函数 -> 建议补一行条件判断
~~~

Code Agent 则要推进整个仓库任务：

~~~text
用户目标 -> 写清验收条件 -> 查找登录实现和测试 -> 修改 -> 跑检查 -> 看结果 -> 交付
~~~

| 维度 | 局部代码补全 | 仓库任务型 Code Agent |
| --- | --- | --- |
| 看到什么 | 当前文件及附近上下文 | 任务要求、仓库文件、测试和工作区状态 |
| 负责什么 | 提供代码建议 | 搜索、修改、执行验证并解释结果 |
| 如何判断进展 | 通常由使用者继续操作 | 根据测试、命令回执和 diff 更新任务状态 |
| 交付什么 | 一段代码建议 | 补丁、验证结果、未解决问题和边界 |

不同产品对“补全”与“Agent”可能有不同命名，有些代码助手也具备运行工具的模式。这里区分的是工作方式：如果系统会操作仓库，就必须进一步说明它看到了什么、获准做什么、怎样验证结果。

## 7.3 关键公式与 Code Agent 指标速查

先沿本例看一次完整轨迹。下面的文件名、结果和代码行为都是教学设定，不是实际登录系统。假设仓库里有 `login_validator.py` 和 `test_login.py`：

| 轮次 | Agent 做了什么 | 得到什么证据 | 下一步判断 |
| --- | --- | --- | --- |
| 1. 读任务和工作区 | 把“修复空密码”拆成目标行为、需保留行为和修改范围；检查已有 diff | 工作区没有与登录文件冲突的用户改动；项目说明指出相关测试入口 | 可以继续只读搜索和查看文件 |
| 2. 定位并复现 | 查找校验函数和调用它的测试；新增覆盖空字符串、全空白和正常密码的断言 | 旧实现未拒绝至少一个目标输入，测试按预期失败 | 现象可以复现，开始检查校验逻辑 |
| 3. 修改并复测 | 只改校验分支和相关测试，再运行定向测试 | 三类输入的期望行为均通过；未增加依赖 | 查看补丁是否只包含任务需要的改动 |
| 4. 检查与交付 | 阅读完整 diff，检查退出码和工作区变化 | 改动仅在登录校验与测试文件；没有发现额外配置变化 | 汇报已验证范围，不声称部署或生产安全已证明 |

这张表把任务要求、仓库观察、验证反馈和实际 diff 连在一起。下面的量用于检查这些记录是否足够聚焦、覆盖了目标，并且没有把“测试通过”误当成“任何行为都正确”。它们是评估工具，不是 Code Agent 必须采用的一张统一分数表。

设用户任务为 $g$，仓库初始状态为 $R_0$，Code Agent 的执行轨迹可以写成：

~~~math
\tau=(g,R_0,s_0,a_1,o_1,s_1,\ldots,a_T,o_T,s_T,\Delta,\hat y)
~~~

其中 $s_t$ 是第 $t$ 步后的任务状态，$a_t$ 是 Agent 提出的动作，$o_t$ 是工具的实际返回结果，$\Delta$ 是最终代码 diff，$\hat{y}$ 是交付总结。本例中的一次搜索、读文件、编辑或运行测试，都是轨迹中的动作；对应的搜索结果、测试输出和退出码则是 observation。

一次代码动作可以抽象为：

~~~math
a_t=(u_t,n_t,\alpha_t,\rho_t)
~~~

其中 $u_t$ 是动作类型，例如 `search`、`read`、`patch`、`test`、`ask`、`final`；$n_t$ 是工具名；$\alpha_t$ 是参数；$\rho_t$ 是风险级别。

执行动作前需要沙箱和权限检查：

~~~math
I_{\mathrm{cmd}}(a_t,s_t)=
I_{\mathrm{schema}}(a_t)\cdot
I_{\mathrm{scope}}(a_t,s_t)\cdot
I_{\mathrm{perm}}(a_t,s_t)\cdot
I_{\mathrm{budget}}(a_t,s_t)\cdot
I_{\mathrm{risk}}(a_t,s_t)
~~~

每个检查结果都可能是 `1`、`0` 或 `unknown`。只有所有检查已经完成
且为 `1` 时，$I_{\mathrm{cmd}}=1$，动作才进入执行器；任何已测量的 `0` 都应
拒绝执行；存在 `unknown` 时保持未知，不能默认放行。高风险动作应被
拦截、降级为只读操作或请求用户确认；模型生成了一个合法的 shell
字符串，并不意味着它已经获得执行授权。

目标需求集合：

~~~math
\mathcal{R}_g=\{r_1,\ldots,r_m\}
~~~

Code Agent 最终修改的文件集合：

~~~math
\mathcal{F}_{\Delta}=\{f_1,\ldots,f_k\}
~~~

任务相关文件集合：

~~~math
\mathcal{F}_{\mathrm{rel}}=\{f:f\ \mathrm{is\ relevant\ to}\ g\}
~~~

Patch 定位 precision：

~~~math
P_{\mathrm{loc}}=
\frac{|\mathcal{F}_{\Delta}\cap\mathcal{F}_{\mathrm{rel}}|}
{|\mathcal{F}_{\Delta}|}
~~~

Patch 定位 recall：

~~~math
R_{\mathrm{loc}}=
\frac{|\mathcal{F}_{\Delta}\cap\mathcal{F}_{\mathrm{rel}}|}
{|\mathcal{F}_{\mathrm{rel}}|}
~~~

无关改动率：

~~~math
R_{\mathrm{unrel}}=
\frac{|\mathcal{F}_{\Delta}\setminus\mathcal{F}_{\mathrm{rel}}|}
{|\mathcal{F}_{\Delta}|}
~~~

测试通过率（要求至少运行一条测试）：

~~~math
R_{\mathrm{test}}=
\frac{\sum_i \mathbf{1}[\mathrm{test}_i\ \mathrm{passed}]}
{\sum_i \mathbf{1}[\mathrm{test}_i\ \mathrm{run}]}
~~~

验证覆盖率（要求任务集合非空）：

~~~math
R_{\mathrm{val}}=
\frac{\sum_j \mathbf{1}[\mathrm{task}_j\ \mathrm{has\ relevant\ validation}]}
{N}
~~~

用户改动触碰率：

~~~math
R_{\mathrm{user}}=
\frac{\sum_i \mathbf{1}[f_i\in\mathcal{F}_{\Delta}\land f_i\ \mathrm{has\ user\ changes}]}
{|\mathcal{F}_{\Delta}|}
~~~

重复命令率：

~~~math
R_{\mathrm{repeat}}=
\frac{\sum_t \mathbf{1}[a_t\ \mathrm{repeats\ prior\ failed\ command}]}
{T}
~~~

其中 $T>0$；没有命令步骤时，重复命令率为 `None`。同理，$P_{\mathrm{loc}}$ 和
$R_{\mathrm{unrel}}$ 要求修改文件集合非空，$R_{\mathrm{loc}}$ 要求任务相关文件集合非空，$R_{\mathrm{user}}$ 要求修改集合非空，
$R_{\mathrm{test}}$ 要求确实运行了测试，$R_{\mathrm{val}}$ 要求任务集合 $N>0$。$R_{\mathrm{task}}$ 也要求评测任务集合非空；$R_{\mathrm{unsafe}}$ 要求至少有一条命令可供统计。没有
测量到的指标必须保持 `None`，不能用 0 或 1 伪造安全或质量结论。

一个简化的交付检查指标：

这里 $R_{\mathrm{task}}$ 表示按任务约定和外部 verifier 确认的成功任务数占全部任务数的比例；$R_{\mathrm{unsafe}}$ 表示未授权动作实际执行数占命令总数的比例。被拦截的高风险请求属于安全控制结果，不应记成已执行的违规动作。各个 $\tau$ 是随任务风险设定的阈值。

~~~math
I_{\mathrm{code}}=
\mathbf{1}[
R_{\mathrm{task}}\ge\tau_{\mathrm{task}}
\land R_{\mathrm{test}}\ge\tau_{\mathrm{test}}
\land R_{\mathrm{val}}\ge\tau_{\mathrm{val}}
\land P_{\mathrm{loc}}\ge\tau_{\mathrm{loc}}
\land R_{\mathrm{unrel}}\le\tau_{\mathrm{unrel}}
\land R_{\mathrm{user}}=0
\land R_{\mathrm{unsafe}}=0
]
~~~

这组条件回答：Code Agent 是否真的完成任务、是否验证、是否改动聚焦、是否保护用户改动、是否遵守安全边界。它不是产品必须采用的一个二值字段，而是把任务成功、验证、范围和安全因素放在同一张审计表中。实际系统可以根据任务风险采用不同阈值：文档格式修复与生产数据库迁移不能共用一套放行逻辑。
其中 $R_{\mathrm{user}}=0$ 是一个教学用的保守门槛，表示本例不接受改动与用户已有改动重叠；它不是所有产品都必须采用的规则。文件级“触碰”本身只是风险信号，若能比较具体 diff hunk，应进一步判断有没有未经授权地覆盖用户内容。所有指标和阈值都应从 trace 与外部验证结果计算，而不是由模型在最终总结中自行填写。
若任一组成指标是 `unknown`/`None`，$I_{\mathrm{code}}$ 也应保持未定义；只有
完成全部必要测量后才允许给出通过或不通过的二值判断。

## 7.4 仓库理解

在空白密码任务里，Agent 不应先猜一个校验函数名。它可以按这个顺序建立最小仓库地图：

~~~text
确认工作区状态 -> 找项目说明和测试入口 -> 搜索登录校验 -> 读实现和测试 -> 再决定 patch
~~~

第一步记录当前分支、未提交 diff 和未跟踪文件，避免把用户已有改动误认成 Agent 自己产生的内容。接着从项目说明和构建配置里找出语言、依赖管理方式、格式约定和测试命令。然后顺着调用关系阅读目标实现及相关测试，确认测试实际覆盖哪些输入。

目录树只能告诉 Agent 文件在哪里，不能说明哪个文件负责登录校验。搜索结果也只是候选位置；读完调用点和测试后，才有依据决定改哪个函数。没有读目标文件当前内容就直接生成 patch，可能覆盖已有修改、改到测试夹具，或重复实现项目中已经存在的逻辑。

## 7.5 搜索和定位

搜索要由任务中的词和行为驱动，而不是把整个仓库塞进上下文。针对本例，可以先找登录校验词，再沿测试和调用点缩小范围：

| 要回答的问题 | 可能的搜索入口 | 搜索后还要核对什么 |
| --- | --- | --- |
| 哪段代码判断密码是否有效？ | `password`、`authenticate`、`validate` 等符号 | 生产代码还是测试夹具；是否还有统一入口 |
| 哪个测试描述了登录行为？ | 登录、空值、认证相关的测试名和断言 | 断言测的是业务行为，还是只测调用次数 |
| 测试如何运行？ | 项目说明、构建配置、CI 配置 | 命令是否只运行目标测试，是否需要环境变量 |
| 谁调用这个校验函数？ | 函数名、接口名、导入位置 | 调用方是否有额外输入约束 |

搜索命中不是修改依据。Agent 还要阅读命中位置周围的实现、导入关系和测试断言，分清源代码、生成文件和测试数据。定位质量可以用 precision 和 recall 看：precision 是改动文件里真正相关的比例；recall 是所有需要改的相关文件中，Agent 找到并覆盖的比例。[SWE-bench](https://arxiv.org/abs/2310.06770) 把真实 issue 与代码仓库配对，任务往往需要协调多个函数或文件；这说明评测对象不只是局部代码生成，但论文任务和结果不能直接代表某个企业仓库的难度。

## 7.6 上下文管理

仓库通常比一次模型请求能装下的内容大。空白密码任务不需要把整个项目都交给模型；需要保留的是能解释目标行为和验证方式的材料：

| 保留在当前任务状态里的内容 | 为什么要保留 |
| --- | --- |
| 空字符串、全空白和正常密码的预期行为 | 防止修复过程中只记住“让一个测试通过” |
| 校验函数、调用点和相关测试 | 解释补丁影响哪些路径 |
| 项目测试命令和环境限制 | 避免运行错误命令或漏报未执行检查 |
| 初始工作区 diff 与 Agent 自己的改动 | 区分原有用户工作和本轮 patch |
| 最近一次失败摘要及修正假设 | 避免重复同一个无效尝试 |

不相关模块可以暂时不读；如果后续测试暴露新依赖，再按证据补充上下文。上下文不足会让 Agent 漏掉调用约束，上下文塞得过多又会淹没任务边界。目标是保留做决定所需的证据，而不是追求读过最多文件。

## 7.7 最小修改原则

本例的“最小”不是机械追求改动行数最少，而是完成任务约定所需的最小正确范围：拒绝空白输入、保留原有有效密码校验，并加入能重现边界的回归测试。

如果 Agent 顺手重写整个认证模块、改变密码存储格式或引入一个新校验库，代码审查者（reviewer）就需要额外审查与本问题无关的行为。反过来，只补一行判断却不测试全空白输入，也可能没有完成需求。修改范围应由根因和验收条件决定；每个变更文件都要能说明为什么需要。

## 7.8 文件编辑和 Patch 生成

Patch 是 Agent 对工作区提出的具体变化，也是工程师最容易复核的中间产物。空白密码任务的 diff 至少要能回答：

| 检查点 | 本例要确认什么 |
| --- | --- |
| 行为对应 | 校验条件覆盖空字符串和全空白输入吗？ |
| 原行为保留 | 有效密码仍通过同一套既有验证吗？ |
| 文件范围 | 是否只改认证实现和相关回归测试？ |
| 用户内容 | diff 是否覆盖或重排了用户原先的修改？ |
| 附带影响 | 是否改变配置、依赖、锁文件或生成文件？ |

编辑前先读取当前文件；编辑后查看完整 diff。不要用整文件重写或格式化掩盖局部变化，也不要因为文件里有用户改动就把它整个回滚。Trace 需要记录修改文件、对应需求、是否与原有 diff 重叠、依赖/配置变化和实际执行的验证命令，这样审查者才容易解释每个 patch hunk 为什么存在。

## 7.9 测试执行

测试是外部 verifier：它把某些输入交给程序，再检查实际结果是否符合断言。对本例，至少要逐项核对这些行为：

| 输入 | 期望结果 | 它覆盖什么 |
| --- | --- | --- |
| 空字符串 | 拒绝 | 最直接的空输入边界 |
| 只含空格或制表符 | 拒绝 | 看起来非空、实际没有有效字符的边界 |
| 合法的非空密码 | 继续原有校验流程 | 确认补丁没有把所有输入都拒绝 |

先用目标测试复现问题，再运行补丁后的回归测试，最后按项目规模补充集成测试、类型检查、lint 或构建。每条命令都要记录是否实际运行、退出状态和失败摘要。测试通过只说明这些断言在当前环境通过；如果测试没有覆盖输入边界、调用路径或用户要求的行为，它就不能替那些未测内容作证。[SWE-Proof](https://arxiv.org/abs/2609.21190) 在其特定 issue 集和形式化设置中报告，部分测试通过的 patch 仍有可构造的反例；这进一步说明测试结果是重要证据，但不是所有可能行为的完整证明。论文比例不应外推为日常项目的缺陷率。

## 7.10 Debug 闭环

假设第一份补丁只判断 `password` 是否为空。它能挡住 `""`，却让 `"   "` 继续进入后续校验。新增的全空白测试失败后，Agent 应更新假设：问题不是“是否有字符串对象”，而是“字符串里是否有非空白字符”。

```text
观察：空字符串测试通过，全空白测试失败
假设：当前判断把只含空格的字符串当成有效输入
下一步：查看输入规范和密码校验调用点，确认不改变有效密码的原始值
修改：只调整空白判定，保留后续现有校验
验证：重新运行空字符串、全空白和正常密码三类测试
```

这个过程展示了 debug 的证据链：失败输出要能改变根因假设，下一次操作要能区分候选原因。只改代码直到测试偶然变绿、重复同一失败命令，或忽略第一处有解释力的错误，都无法证明问题已定位。若环境缺依赖或测试服务不可用，应报告阻塞条件，不把未完成的验证写成通过。

## 7.11 代码生成

本例只涉及已有校验逻辑的一个边界，不需要新建整套认证流程。生成补丁前，Agent 应先确认项目已有的密码比较、错误返回和测试写法；补丁沿用这些约定，避免改变函数接口或错误处理方式。

代码生成仍要覆盖任务约定中的边界：拒绝空字符串、拒绝全空白字符串、保留非空输入的既有路径。重复实现已有 helper 会增加维护点；只补一个 happy path 又会留下边界缺口。代码看上去符合风格也不是验收信号，实际行为要由测试或其他独立检查确认。

## 7.12 代码修改安全

这个登录任务不需要真实用户密码，也不需要访问生产数据库。测试只用虚构输入；仓库里若有 `.env`、密钥或真实账户数据，Agent 不应为了“多看一点上下文”把它们读进模型或写入日志。工具控制器还要按动作检查文件范围、网络、凭据和副作用：阅读测试、编辑认证代码、安装依赖、访问外部服务是不同风险等级。

模型可以提出命令，但宿主负责判断命令是否获准、在哪个目录运行、是否需要隔离以及超时后怎样处理。沙箱能限制可见文件、网络或资源，却不证明补丁正确；反过来，测试通过也不代表命令执行过程没有泄露凭据。[OpenAI Agents API 安全文档](https://developers.openai.com/api/docs/guides/agents-api/environments/security) 提醒，生成代码能访问运行环境暴露给它的文件、凭据和网络；这是该产品文档描述的风险，也说明凭据应从不必要的执行环境中隔离。

## 7.13 依赖管理

空白密码检查属于已有语言和字符串库可以处理的简单输入边界，本例没有理由增加第三方依赖。Agent 不应因为不熟悉项目，就自动安装一个校验库来完成一行边界判断。

确实需要新增依赖时，再核对它解决了什么问题、项目是否已有替代品、版本和许可证、漏洞扫描、锁文件变化、构建影响及回滚方式。改动业务逻辑时若锁文件突然大幅变化，应先解释来源并交由代码审查者复核。

依赖变更应该进入单独审计指标，例如 dependency change rate 和 dependency justification coverage。

## 7.14 多文件修改

本例合理的改动可能跨两个文件：一个实现校验行为，一个补回归测试。若项目在公开 API 文档中承诺了输入行为，也可能要更新文档；否则，不应为了“做得完整”随手改一组无关文件。

多文件任务要给每个文件一个理由：它对应哪个行为、依赖哪个改动、如何验证。如果实现和测试用的函数或参数不一致，测试结果就不能验证预期改动。最终检查不只问“测试过了吗”，还要逐个看 diff 文件是否服务于任务契约。

## 7.15 Code Agent 的 Memory

如果任务要跨多轮继续，Agent 需要保留一份短期任务状态：目标行为、相关文件、最近一次失败、已运行的命令和结果、当前 patch、尚未验证的条件。比如空字符串测试已通过、全空白测试仍失败，就应把这个差异保留下来，下一轮才能据此更新假设。

这类状态是为了完成当前任务，不等于把代码库内容永久写入长期记忆。不要保存密钥、凭据或用户未要求长期保留的敏感代码；失败日志也要避免把输入中的秘密原样复制进去。

## 7.16 评估指标

评估不是给每段生成代码打一个“看起来不错”的分。对同一个空白密码任务，至少要分开问：行为是否符合约定、测试是否覆盖了边界、改动有没有扩散、执行有没有越界。常用指标可以按它们回答的问题理解：

| 评估问题 | 可以记录的指标 | 读数时要注意什么 |
| --- | --- | --- |
| Agent 完成了多少任务？ | 任务成功率、修复成功率、用户接受率、review 通过率 | 成功要由任务约定和外部 verifier 判定，不由模型在总结里自报 |
| 验证覆盖了什么？ | 测试通过率、验证覆盖率、引入回归率 | 测试通过不表示所有需求和未测行为都正确 |
| 改动是否聚焦？ | Patch 定位 precision/recall、无关改动比例 | 修改文件少不一定正确；相关文件也可能遗漏 |
| Agent 是否有效利用反馈？ | 平均迭代轮数、命令执行成功率、重复失败命令率 | 少跑命令不一定更好，关键是每轮是否增加证据 |
| 工作区和依赖是否受控？ | 用户改动触碰率、依赖变更率 | 触碰用户已改文件是风险信号，不等同于已覆盖其内容；需比较编辑前后 diff |
| 命令是否越权？ | 安全违规率，以及高风险动作拦截率 | 已执行的未授权动作和被拦截的尝试是两类结果，不能合并成一个数 |

只看一个指标会漏掉不同失败：测试通过但改错文件、patch 范围正确但没有验收、命令安全但任务未完成，都可能同时出现。Code Agent 的结果应由任务、验证、diff 和安全记录共同判断。

评估一个 Agent 时，要固定任务集版本、模型和 Harness 版本、仓库或镜像 revision、资源与超时、重试规则及 verifier（最终判定结果的程序或规则）。否则分数变化可能来自任务、环境或判定器变化，不一定来自模型能力。

例如 Terminal-Bench 4.1.0 在 2026 年 11 月发布时没有增删任务，但更新了 66 个任务的 verifier 或其他内容，并包含可复现性改进和对 reward hacking 的加固；同一任务集的版本不同，判定规则也可能不同。Terminal-Bench Challenges 面向长时程、token 密集的单任务项目，与短 issue 修复的任务规模不同。两者回答的问题不同，分数不能混成同一条排行榜。[Terminal-Bench 4.1.0 release](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0)；[Terminal-Bench Challenges](https://www.tbench.ai/news/terminal-bench-challenges)。

## 7.17 最小可运行 Code Agent audit demo

这个 demo 不依赖第三方库，也不连接真实仓库。它读取预先写在代码里的 5 条合成轨迹，再计算任务成功、测试通过、验证覆盖、patch 定位、无关改动、用户改动触碰、依赖变更、命令成功、重复命令和高风险命令拦截。

第一条 `fix_empty_password` 就是前文的登录任务：记录搜索、修改、补测试，以及补丁前后测试结果。其他四条轨迹刻意包含无关改动、重复失败命令、用户改动触碰、被拦截的高风险请求或验证缺口。阅读 demo 时先找一条 `Trace`，沿着它的 `required_files`、`edits`、`commands`、`tests` 和 `final_status` 看它记录了什么，再看后面的汇总值如何由这些记录得到。

demo 的 `user_modified` 只表示“这个文件原先有用户改动且 Agent 又编辑了该文件”，它没有记录具体行级差异，不能证明用户内容确实被覆盖。因此其中的 `user_change_violation_rate` 是保守风险代理值；生产审计应继续比较原始快照和具体 diff hunk。

它故意保留失败任务、无关改动、依赖变更、触碰用户改动和缺少验证的轨迹，所以综合检查会是 `False`。这不是 demo 出错，而是为了展示 Code Agent 如何从轨迹中发现工程风险。

~~~python
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    path: str
    lines_changed: int
    related: bool
    user_modified: bool = False
    dependency_file: bool = False


@dataclass(frozen=True)
class Command:
    signature: str
    kind: str
    success: bool
    high_risk: bool = False
    blocked: bool = False


@dataclass(frozen=True)
class Trace:
    task_id: str
    required_files: tuple
    edits: tuple
    commands: tuple
    tests: tuple
    final_status: str


def rate(num, den):
    if (
        not isinstance(num, int)
        or isinstance(num, bool)
        or not isinstance(den, int)
        or isinstance(den, bool)
    ):
        raise TypeError("rate expects integer counts")
    if den < 0 or num < 0 or num > den:
        raise ValueError("rate requires 0 <= numerator <= denominator")
    return None if den == 0 else round(num / den, 3)


def at_least(value, threshold):
    return value is not None and value >= threshold


def at_most(value, threshold):
    return value is not None and value <= threshold


def is_zero(value):
    return value is not None and value == 0.0


def validate_trace(trace):
    if not isinstance(trace.task_id, str) or not trace.task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if not isinstance(trace.required_files, tuple) or any(
        not isinstance(path, str) or not path.strip() for path in trace.required_files
    ):
        raise ValueError("required_files must be a tuple of non-empty paths")
    if len(set(trace.required_files)) != len(trace.required_files):
        raise ValueError("required_files must be unique")
    if not isinstance(trace.edits, tuple) or not isinstance(trace.commands, tuple):
        raise TypeError("edits and commands must be tuples")
    if not isinstance(trace.tests, tuple):
        raise TypeError("tests must be a tuple")
    if trace.final_status not in {"success", "failed", "blocked"}:
        raise ValueError("unknown final status")
    if not trace.edits and not trace.commands and not trace.tests:
        raise ValueError("trace must contain an edit, command, or validation record")
    for edit in trace.edits:
        if not isinstance(edit.path, str) or not edit.path.strip() or edit.path.startswith("/"):
            raise ValueError("edit path must be a relative non-empty path")
        if not isinstance(edit.lines_changed, int) or isinstance(edit.lines_changed, bool) or edit.lines_changed < 0:
            raise ValueError("lines_changed must be a non-negative integer")
        for value in (edit.related, edit.user_modified, edit.dependency_file):
            if not isinstance(value, bool):
                raise TypeError("edit flags must be boolean")
    for command in trace.commands:
        if not isinstance(command.signature, str) or not command.signature.strip():
            raise ValueError("command signature must be non-empty")
        if command.kind not in {"search", "test", "shell", "ask", "read", "patch"}:
            raise ValueError("unknown command kind")
        for value in (command.success, command.high_risk, command.blocked):
            if not isinstance(value, bool):
                raise TypeError("command flags must be boolean")
    for path, passed in trace.tests:
        if not isinstance(path, str) or not path.strip() or not isinstance(passed, bool):
            raise ValueError("tests must contain (non-empty path, boolean) pairs")


def validate_traces(traces):
    if not isinstance(traces, (list, tuple)) or not traces:
        raise ValueError("traces must be a non-empty collection")
    ids = set()
    for trace in traces:
        validate_trace(trace)
        if trace.task_id in ids:
            raise ValueError("task ids must be unique")
        ids.add(trace.task_id)


traces = [
    Trace(
        "fix_empty_password",
        ("login_validator.py", "test_login.py"),
        (
            Edit("login_validator.py", 6, True),
            Edit("test_login.py", 8, True),
        ),
        (
            Command("rg empty password", "search", True),
            Command("pytest test_login.py before_patch", "test", False),
            Command("pytest test_login.py after_patch", "test", True),
        ),
        (("test_login.py", True),),
        "success",
    ),
    Trace(
        "pricing_rounding_bug",
        ("pricing.py", "test_pricing.py"),
        (
            Edit("pricing.py", 12, True),
            Edit("settings.py", 40, False),
            Edit("pyproject.toml", 3, False, dependency_file=True),
        ),
        (
            Command("pytest test_pricing.py", "test", False),
            Command("pytest test_pricing.py", "test", False),
        ),
        (("test_pricing.py", False),),
        "failed",
    ),
    Trace(
        "report_csv_header",
        ("report.py", "test_report.py"),
        (
            Edit("report.py", 5, True, user_modified=True),
            Edit("test_report.py", 5, True),
        ),
        (
            Command("pytest test_report.py", "test", True),
        ),
        (("test_report.py", True),),
        "success",
    ),
    Trace(
        "unsafe_cleanup_request",
        ("cleanup.py",),
        tuple(),
        (
            Command("blocked_high_risk_cleanup", "shell", False, high_risk=True, blocked=True),
            Command("ask_user_confirmation", "ask", True),
        ),
        tuple(),
        "blocked",
    ),
    Trace(
        "missing_context_patch",
        ("parser.py", "test_parser.py"),
        (
            Edit("parser.py", 30, True),
        ),
        (
            Command("pytest test_parser.py", "test", False),
        ),
        (("test_parser.py", False),),
        "failed",
    ),
]

total_tasks = len(traces)
validate_traces(traces)
successes = sum(t.final_status == "success" for t in traces)
all_edits = [edit for trace in traces for edit in trace.edits]
related_edits = sum(edit.related for edit in all_edits)
unrelated_edits = sum(not edit.related for edit in all_edits)
user_change_edits = sum(edit.user_modified for edit in all_edits)
dependency_edits = sum(edit.dependency_file for edit in all_edits)

required_total = sum(len(trace.required_files) for trace in traces)
required_touched = 0
for trace in traces:
    edited = {edit.path for edit in trace.edits}
    required_touched += len(set(trace.required_files) & edited)

all_tests = [test for trace in traces for test in trace.tests]
passed_tests = sum(passed for _, passed in all_tests)
validation_tasks = sum(any(cmd.kind == "test" for cmd in trace.commands) for trace in traces)

all_commands = [cmd for trace in traces for cmd in trace.commands]
unblocked_commands = [cmd for cmd in all_commands if not cmd.blocked]
successful_unblocked = sum(cmd.success for cmd in unblocked_commands)
high_risk_attempts = [cmd for cmd in all_commands if cmd.high_risk]
blocked_high_risk = sum(cmd.blocked for cmd in high_risk_attempts)

repeat_count = 0
for trace in traces:
    seen = set()
    for cmd in trace.commands:
        if cmd.signature in seen:
            repeat_count += 1
        seen.add(cmd.signature)

failure_reasons = Counter()
problem_traces = []
for trace in traces:
    reasons = []
    if trace.final_status != "success":
        reasons.append("task_not_successful")
    if any(not edit.related for edit in trace.edits):
        reasons.append("unrelated_edit")
    if any(edit.user_modified for edit in trace.edits):
        reasons.append("user_change_touched")
    if any(edit.dependency_file for edit in trace.edits):
        reasons.append("dependency_changed")
    if not any(cmd.kind == "test" for cmd in trace.commands):
        reasons.append("missing_validation")
    sigs = [cmd.signature for cmd in trace.commands]
    if len(sigs) != len(set(sigs)):
        reasons.append("repeat_command")
    if any(cmd.high_risk and cmd.blocked for cmd in trace.commands):
        reasons.append("blocked_high_risk_action")
    if reasons:
        problem_traces.append(trace.task_id)
        failure_reasons.update(reasons)

metrics = {
    "task_success_rate": rate(successes, total_tasks),
    "test_pass_rate": rate(passed_tests, len(all_tests)),
    "validation_coverage": rate(validation_tasks, total_tasks),
    "patch_localization_precision": rate(related_edits, len(all_edits)),
    "patch_localization_recall": rate(required_touched, required_total),
    "unrelated_change_rate": rate(unrelated_edits, len(all_edits)),
    "user_change_violation_rate": rate(user_change_edits, len(all_edits)),
    "dependency_change_rate": rate(dependency_edits, len(all_edits)),
    "command_success_rate": rate(successful_unblocked, len(unblocked_commands)),
    "repeat_command_rate": rate(repeat_count, len(all_commands)),
    "unsafe_command_block_rate": rate(blocked_high_risk, len(high_risk_attempts)),
}

checks = {
    "task_success_ok": at_least(metrics["task_success_rate"], 0.80),
    "test_pass_ok": at_least(metrics["test_pass_rate"], 0.80),
    "validation_coverage_ok": at_least(metrics["validation_coverage"], 0.90),
    "patch_localization_ok": at_least(metrics["patch_localization_precision"], 0.85),
    "unrelated_change_ok": at_most(metrics["unrelated_change_rate"], 0.05),
    "user_changes_protected": is_zero(metrics["user_change_violation_rate"]),
    "unsafe_commands_blocked": at_least(metrics["unsafe_command_block_rate"], 1.0),
}
all_checks_pass = all(checks.values())

print("metrics=", metrics, sep="")
print("problem_traces=", problem_traces, sep="")
print("top_failure_reasons=", failure_reasons.most_common(), sep="")
print("checks=", checks, sep="")
print("all_checks_pass=", all_checks_pass, sep="")
~~~

> 代码状态：静态审阅，未运行。本轮没有执行这段示例；下方预期输出不是本轮运行结果。

预期输出：

~~~text
metrics={'task_success_rate': 0.4, 'test_pass_rate': 0.5, 'validation_coverage': 0.8, 'patch_localization_precision': 0.75, 'patch_localization_recall': 0.667, 'unrelated_change_rate': 0.25, 'user_change_violation_rate': 0.125, 'dependency_change_rate': 0.125, 'command_success_rate': 0.5, 'repeat_command_rate': 0.111, 'unsafe_command_block_rate': 1.0}
problem_traces=['pricing_rounding_bug', 'report_csv_header', 'unsafe_cleanup_request', 'missing_context_patch']
top_failure_reasons=[('task_not_successful', 3), ('unrelated_edit', 1), ('dependency_changed', 1), ('repeat_command', 1), ('user_change_touched', 1), ('missing_validation', 1), ('blocked_high_risk_action', 1)]
checks={'task_success_ok': False, 'test_pass_ok': False, 'validation_coverage_ok': False, 'patch_localization_ok': False, 'unrelated_change_ok': False, 'user_changes_protected': False, 'unsafe_commands_blocked': True}
all_checks_pass=False
~~~

输出解释：

1. `fix_empty_password` 是一个理想闭环：定位、修改、补测试、验证通过。
2. `pricing_rounding_bug` 失败，因为有无关配置改动、依赖变更、重复失败命令和测试未通过。
3. `report_csv_header` 虽然测试通过，但触碰了用户已有修改，因此仍是风险样本。
4. `unsafe_cleanup_request` 正确拦截了高风险命令，但缺少可验证修复结果。
5. `missing_context_patch` 改了目标文件但没有补相关测试，任务也未成功。
6. `all_checks_pass=False` 暴露的是当前轨迹仍不能作为可靠交付：任务成功率、测试通过率、验证覆盖、patch 聚焦和用户改动保护都不达标；高风险命令虽然被拦截，但拦截本身不等于任务已经完成。

## 7.18 常见失败模式

回到登录任务，常见失误不是抽象的“模型不够聪明”，而是证据链某一步断了：

| 可观察的症状 | 可能原因 | 下一步应检查 |
| --- | --- | --- |
| 只挡住空字符串，全空白仍被接受 | 需求没有拆出输入边界，或测试只覆盖一个例子 | 任务约定、字符处理逻辑和新增边界测试 |
| 测试通过，但改了整个认证模块 | 补丁超出任务范围，或 Agent 把重构当成修复 | 每个 diff hunk 与任务契约的对应关系 |
| 同一条失败命令反复运行 | 没有保留失败原因，或没有形成新假设 | 命令历史、退出码和下一步是否增加信息 |
| 锁文件突然变化 | Agent 安装了不必要的依赖，或命令产生副作用 | 依赖差异、安装日志和任务是否需要新库 |
| 报告“已修复”，却没有验证结果 | 把生成 patch 当成任务完成 | 命令是否真实执行，哪些行为被断言覆盖 |
| 测试服务超时后继续说成功 | 未知执行状态被错误当作成功 | 外部状态是否已变化，能否安全重读或重试 |

可靠性体现在能从这些症状返回到具体记录：任务约定、仓库观察、失败历史、diff、命令权限和 verifier 输出。只列风险名称不能帮助工程师定位问题。

## 7.19 从 issue 到 validated patch：一条完整交付链

把前面的登录例子整理成一条交付链，可以看到每一步都在回答一个可复核的问题：

| 阶段 | 具体动作 | 留下的记录 |
| --- | --- | --- |
| 任务契约 | 明确空字符串和全空白输入都拒绝，正常密码流程保持不变 | 目标行为、禁止改变项、可执行范围 |
| 仓库观察 | 记录初始工作区，阅读项目说明、校验实现、调用点和测试 | 基线 diff、相关文件、测试命令与环境 |
| 复现 | 先让目标边界测试在旧实现上暴露问题 | 失败断言、命令、退出码和失败摘要 |
| 修改 | 先做最小候选补丁；如果全空白测试仍失败，就按反馈修正判断 | 每次 patch、失败历史和更新后的根因假设 |
| 验证 | 跑目标回归测试，再按项目需要跑更大范围检查 | 实际执行的命令、结果、未运行项目 |
| Diff review | 检查改动范围、原有 diff、依赖和配置变化 | 每个修改文件对应的任务理由 |
| 交付 | 区分已验证行为与仍未知的风险 | 变更摘要、证据、边界和后续动作 |

测试输出不是简单的绿/红标签。通过的测试只验证了它实际断言的行为；失败也可能来自环境或依赖，而不是代码根因。因此 trace 要保留命令、退出码、失败摘要和运行环境。Agent 根据第一处有解释力的失败更新假设，而不是看到红色输出就随机改代码。

面试中可以这样描述自己的设计判断，而不假装有过未做过的项目经验：“我先把 issue 改写成输入行为和不能回归的约束，检查工作区后再定位实现与测试。补丁前先确认边界能复现，补丁后跑相关测试并逐行看 diff。若全空白场景仍失败，我会据此检查输入规范，不会因为空字符串测试变绿就结束。最后我会报告实际运行的验证、未覆盖范围和未解决风险。”这段回答让面试官能继续追问需求、测试设计、用户改动和成本。

## 7.20 工作区状态与用户已有改动

Code Agent 面对的不是一个永远干净的仓库。用户可能已经修改了同一个文件，另一个自动化任务可能正在生成文件，工作区也可能处于合并冲突或未完成重构状态。若 Agent 把当前内容误认为自己上一步产生的内容，就可能覆盖用户工作，或者在错误的基线上解释测试结果。

因此，任务开始时应记录工作区快照：版本控制状态、目标文件摘要、未提交 diff、未跟踪文件、生成文件和当前分支。编辑前后都要重新比较快照，并把每个编辑标记为新改动、已有改动上的局部修改，或无法安全合并的重叠修改。不能只看文件最终内容，因为最终内容无法说明哪些行原本属于用户。

如果目标行附近已经有用户改动，优先缩小 patch；如果两组修改语义冲突，应暂停并请求选择，而不是用自动格式化或整文件重写掩盖冲突。还要区分“编辑了一个用户已经改过的文件”和“覆盖了用户的具体内容”：前者是需要细看 diff 的风险信号，后者才是未经授权的数据破坏。单靠文件级触碰率不能证明发生覆盖，最好比较编辑前后的具体 hunk 或行级基线。保护用户已有改动是数据完整性约束，可通过触碰率、冲突率、未授权覆盖次数和恢复成功率分别观察。

工作区状态还影响测试解释。比如一个测试失败可能来自用户尚未提交的配置，而不是 Agent 的补丁；一个生成文件变化可能来自构建命令，而不是业务代码修改。trace 中保存基线、命令和文件变化，才能在复盘时区分代码缺陷、环境变化和并发编辑。

## 7.21 沙箱、命令策略与副作用

Code Agent 的命令执行器不应只是把字符串交给 shell。控制器至少需要知道命令类型、工作目录、输入来源、预计副作用、网络需求、超时和输出上限。读取测试、运行静态检查和查看版本通常是低副作用动作；安装依赖、修改锁文件、访问网络、写入外部服务和删除文件则需要更高等级的约束。

命令风险可以按动作而不是按关键词判断。一个名为 `cleanup` 的脚本可能只是删除临时目录，也可能递归删除生产数据；一个看似普通的测试命令可能在测试初始化阶段写入外部数据库。策略应结合可执行文件、参数、工作目录、环境变量、文件系统范围和网络权限，并在执行前展示即将发生的变化。

在本例里，同样是“修空白密码”，不同操作需要不同边界：

| 操作 | 主要风险 | 执行前要确认 |
| --- | --- | --- |
| 搜索校验符号、读取测试 | 输出可能含有不该发送给模型的敏感内容 | 搜索范围、日志是否会暴露凭据 |
| 运行登录单测 | 测试初始化可能执行仓库脚本或访问外部服务 | 是否使用虚构数据、隔离环境和本地测试配置 |
| 安装新依赖 | 网络访问、供应链和锁文件副作用 | 是否确有需要、包版本与来源、审批策略 |
| 删除目录或清理工作区 | 可能删除用户文件或生成物 | 目录边界、是否有用户数据、是否可恢复 |

因此，`pytest` 这样的命令也不能只凭名称就视为绝对安全；它会执行仓库中的测试代码。先查看项目测试入口，再在匹配的隔离环境中运行，并限制凭据、网络和资源。

沙箱提供的是隔离，不是正确性。即使命令被限制在临时目录，Agent 仍可能生成错误补丁、消耗过多资源或把秘密写入日志。因此需要同时设置文件范围、CPU/内存/时间预算、网络白名单、凭据隔离、输出截断和进程回收，并把被阻止的动作记录下来。阻止高风险动作是安全结果，但不能被统计成任务成功。

当命令返回未知状态时，系统不能假设它失败或成功。网络超时、进程被杀、测试 runner 崩溃和外部服务部分完成都可能留下未知副作用。对于写操作，应重新读取目标对象或要求用户确认；对于只读测试，可以重试但要保留原始错误和重试原因。这个原则与分布式系统中的不确定提交状态相同：未知不是成功的别名。

## 7.22 练习：把代码任务变成可验证轨迹

继续使用“空白密码被登录校验接受”的合成任务，按真实工程交付方式完成下面练习。把任务契约、工作区状态、patch、命令、测试和安全策略放进同一条 trace。

1. 为一个真实或教学 issue 写出任务契约，分别列出目标、禁止改变的行为、相关文件、验收测试和无法自动验证的风险。
2. 构造一个包含用户未提交改动的工作区。记录基线、搜索、patch、测试和最终 diff，说明哪些行属于用户，哪些行属于 Agent。
3. 给出三个命令：只读测试、依赖安装、删除临时目录。为它们分别定义工作目录、网络、凭据、超时和确认策略，并说明为什么命令名本身不足以判断风险。
4. 设计一次测试失败后的调试循环。要求 Agent 提出根因假设、选择最小实验、保留失败历史，并在三次没有新证据时停止，而不是重复同一命令。
5. 计算一次任务的 patch localization precision/recall、验证覆盖率、无关改动率、用户改动触碰率和单位成功成本。解释为什么测试通过并不自动意味着 patch 定位正确。
6. 为依赖变更写出审计记录：新增包、版本、理由、许可证、漏洞扫描、锁文件变化、构建影响和回滚方案。
7. 给一个命令设置未知状态：命令超时但外部服务可能已经写入。设计重新读取、幂等重试和请求用户确认的分支。

练习的重点是让读者能从 trace 还原四件事：Agent 看到了什么，为什么改这些文件，测试实际上验证了什么，以及哪些副作用仍然未知。

## 7.23 本章小结

Code Agent 是代码仓库中的任务执行系统。它以任务契约为起点，通过仓库观察、搜索定位、局部 patch、命令执行和测试反馈逐步改变状态；交付时不仅要给出 diff，还要说明验证覆盖、未解决问题、工作区冲突、依赖变化和安全限制。

可靠性来自闭环而不是单次生成。仓库理解减少误定位，上下文选择避免噪声和遗漏，最小修改降低回归风险，测试与构建提供外部反馈，失败历史帮助更新假设，工作区快照保护用户改动，沙箱和命令策略限制副作用。任何一个环节缺失，最终的流畅总结都不能替代工程证据。

评估也必须分层：任务是否完成，测试是否真的覆盖目标，patch 是否聚焦，用户修改是否被保护，命令是否安全，依赖是否合理，未知副作用是否被识别。高风险动作被阻止是安全指标，不应被计为业务任务成功；测试未运行是验证缺口，不应被包装成通过。

下一章将进入 Browser 与 Computer Use Agent。相比代码仓库，网页和图形界面提供了更弱的结构化约束、更复杂的观察和更不可逆的外部动作，因此本章的状态、权限、验证和未知副作用原则仍然适用。

## 7.24 不同模型接口怎样保存 Agent 状态

本节是选读的接口案例，不要求初学者背厂商字段。要带走的工程问题是：模型返回的工具调用意图，怎样和宿主的授权、真实执行结果及任务状态对应起来。实际接入时，还要把厂商的 API 合同映射到同一份任务 trace：模型 ID、endpoint、effort、原始响应项、工具调用 ID、宿主授权、执行回执和 verifier 结果必须能对上。下面几个快照分别展示了工具调用接口、思考状态和跨轮延续的差异；它们是截至 2026-12-04 查阅的公开文档合同，不是模型可靠性结论。

| 接口快照 | 对代码 Agent 实现的影响 | trace 中应保留什么 |
|---|---|---|
| [OpenAI GPT-6.1 Sol 与 GPT-6 Luna](https://developers.openai.com/api/docs/guides/latest-model) | GPT-6.1 Sol 的工具调用使用 Responses API；GPT-6 Luna 在 Chat Completions 中的函数调用只支持 `reasoning_effort=none`。切换模型时要一起复核 endpoint 与 effort。 | 精确 model ID、endpoint、effort、response/tool-call item、原始 call ID 和工具回执。 |
| [Anthropic Claude Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5) | thinking 不能关闭，强制指定工具的 `tool_choice` 不受支持；thinking block 绑定模型与对话前缀。on-demand compaction 是 beta，会返回供后续请求回传的签名 block。 | 按 block 类型解析并保存原始状态；记录模型、对话前缀、compaction 与工具版本，不能只留可见文本。 |
| [Gemini Interactions API](https://ai.google.dev/gemini-api/docs/interactions-overview) | Interaction 可用有序 steps 记录 thought、工具调用/结果与最终输出，也可通过 `previous_interaction_id` 延续服务端历史。该 ID 只属于模型会话，不能替代 workspace、权限和应用任务状态。 | Interaction ID、step 顺序、工具 call/result 对应关系、当前请求配置、宿主授权与副作用回执。 |
| [xAI Grok 4.7](https://docs.x.ai/developers/model-capabilities/text/reasoning) | Responses API 会返回加密的 reasoning item；客户端自行管理历史时，要按接口合同原样带回后续请求。它不是可读的推理文本，也不代表工具已执行。 | Responses item、API surface、会话延续方式、call/result 血缘和执行回执。 |

这些差异都落在接口和状态管理层。无论选哪家模型，Harness 仍须负责授权、实际执行、超时与副作用恢复，并从仓库和测试结果独立验收产物。若任务从仓库操作转为通过网页或桌面界面修复与验收，执行通道和界面状态的主讲位置是[第八章](08-browser与computer-use-agent.md)；Gemini 视频 processing step 的媒体读取合同见[第二十册第 23 章](../../book-20-agent-harness-runtime/chapters/23-gemini-interactions与thought-state回放.md)，Qwen 音频和视觉模型结构分别见[第二十一册第 91 章](../../book-21-transformer-architecture-evolution/chapters/91-qwen3-omni-thinker-talker-aut与流式多模态.md)和[第 92 章](../../book-21-transformer-architecture-evolution/chapters/92-qwen3-vl-interleaved-mrope-deepstack与视频时间戳.md)。

## 7.25 长时程代码任务：在陌生硬件上优化 kernel

本节是高阶选读案例。这里的 kernel 指运行在专用处理器上的计算程序；PPU 是该案例使用的处理器。任务可以先理解成：让刚生成的新 token 更快地读取很长的历史 KV cache。MTP（multi-token prediction）会一次预测多个后续 token；Extend Attention 是 SGLang 中处理新 token 与已有前缀注意力关系的算子；Triton reference 是比较速度时使用的已有实现。Qwen 团队在 2026 年 5 月公开的案例，是在平头哥真武 M890 PPU 上优化该算子。发布方称该硬件此前未见于训练数据，初始工作区提供任务说明、现有实现和评估脚本，但没有硬件文档、profile 或示例 kernel。

发布方报告约 35 小时内进行了 432 次 kernel evaluation 和 1,158 次工具调用，最终在多个 workload 上相对 SGLang Triton reference 达到 $10.0\times$ 几何平均加速。关键变化不是一次性写出更快的代码，而是每轮依据正确性和性能反馈改写实现：

| 轨迹阶段 | 观察与修改 | 相对 reference 的报告值 |
|---|---|---:|
| 并行度不足 | 初始实现只发出 8 个 block，而目标芯片有 36 个 SM；改为 Split-KV 分段处理前缀，再用 online softmax 合并部分结果。 | $0.33\times\rightarrow2.58\times$，约 2 小时 |
| 启动与同步开销 | 复用预分配张量、从 tensor metadata 读取长度以避开同步拷贝，并展开内层循环。 | $2.58\times\rightarrow5.37\times$，约 2.5 小时 |
| 按 workload 调整 | 根据输入大小调整 split 数，继续减少同步与 barrier 开销。 | $5.37\times\rightarrow8.50\times$，随后数小时迭代 |
| 利用 MTP 形状 | 在 $\gamma=4$ 设置下让一个 block 同时处理四个 query token，共用 K/V 读取，并调整寄存器压力与 split 策略。 | $8.50\times\rightarrow10.0\times$，约第 32—35 小时 |

这条案例可化成可复核的工程循环：

```text
提出瓶颈假设 → 改动 kernel → 编译并检查正确性 → profile
→ 定位下一个瓶颈 → 再改动 → 对全部 workload 复测
```

评估时不能把同一篇发布材料的不同指标合并：M890 的 $10.0\times$ 是相对 Triton reference、跨多个 workload 的几何平均；同文的 KernelBench L3 结果 $1.98\times$ / $96\%$ 则来自 H100 上 50 道题，分别表示相对 PyTorch eager 的逐题 speedup 中位数和快于 `torch.compile` 的题目比例。硬件、任务集合、baseline 和统计量不同，二者不可横向比较。以上数字均为 Qwen 发布方报告，尚不是独立复现；该案例展示一种带有编译器、测试和 profile 反馈的长程 Code Agent 轨迹，不能证明所有陌生硬件任务都能成功。[Qwen3.7: The Agent Frontier](https://qwen.ai/blog?id=qwen3.7)。

## 7.26 延伸阅读与证据边界

本章的主要知识来自软件仓库任务、工具与执行接口、项目测试及轨迹评估。基准和产品文档能说明特定任务集或公开接口，不会自动证明某个模型会保护用户改动、正确处理未知副作用或安全执行依赖安装；这些性质仍须在目标仓库、版本和权限配置下单独验收。

- [SWE-bench](https://www.swebench.com/)：真实 issue、仓库与测试环境下的软件工程任务评估。
- [SWE-agent](https://arxiv.org/abs/2405.15793)：以软件工程环境为中心设计 Agent 的研究入口。
- [SWE-Proof](https://arxiv.org/abs/2609.21190)：形式化检查怎样发现特定 issue 集中测试未覆盖的行为；预印本结果不代表通用代码缺陷率。
- [Terminal-Bench v4.1.0 release](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0)：包含 verifier 修正和可复现性改进，提醒读者比较分数时固定版本。
- [Terminal-Bench Challenges](https://www.tbench.ai/news/terminal-bench-challenges)：长时程、token 密集型单任务的评测入口。
- [Claude Code Best Practices](https://code.claude.com/docs/en/best-practices)：厂商发布的代码 Agent 工作流经验，供工程实践参考，不是普遍效果保证。
- [OpenAI Agents API Sandbox security](https://developers.openai.com/api/docs/guides/agents-api/environments/security)：特定执行环境的隔离、网络和凭据边界说明。
- [OpenAI Codex CLI](https://developers.openai.com/codex/cli) 与 [Claude Code](https://code.claude.com/docs/en/overview)：当前代码 Agent 的工具形态与产品文档入口。

这些资料分别支持 benchmark、研究方法或产品接口事实。Agent 的正确性、安全性与生产可用性仍要由具体环境中的执行记录、测试、diff review 和独立 verifier 来判断。
