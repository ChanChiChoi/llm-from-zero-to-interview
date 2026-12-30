# 第十七册简介重写（2026-12-30）

## 范围与缘由

- 用户消息（本册原话第 1 条，2026-12-30）：按书名定位、不预设其他范围；只要属于 Agent 与工具调用专题的内容都纳入；按第 25 册/第 23 册简介模式重写第 17 册，并提醒需要联网搜索。
- 本轮只改读者侧 `book-17-agent-tool-use/简介.md`；总纲、目录、正文及其他册未动。
- 按《Agent 与工具调用专题》书名完整定位：覆盖 Agent 基础/任务契约/闭环/系统组成、工具调用/Function Calling/JSON schema/API/参数/执行/回执/错误/幂等/异步/长任务/授权、工具设计/ACI/工具集/选择/描述/输出/错误/分页/复合工具、规划/DAG/ReAct/PAO/静态/动态/混合/ReWOO/LLM Compiler/ToT/Reflexion、记忆/任务/会话/长期/上下文/compaction/context editing/写入/检索/冲突/删除/评估、Agentic RAG/证据账本/多跳/GraphRAG/引用/停止/成本、Code Agent/仓库/补丁/测试/修复/沙箱/benchmark/长时程、Browser/Computer Use/GUI/OS/桌面/网页/视觉/DOM/a11y/坐标/动作/状态/不可逆/注入/评估、Multi-Agent/Swarm/编排/角色/通信/共享状态/任务图/artifact/workspace/租约/幂等/合并/成本/失败 taxonomy/净收益、环境/world model/MDP/POMDP/状态转移/观察投影/reset/verifier/沙箱/公平比较/长任务恢复/版本、Agent 评估/benchmark/污染/隐藏/轮换/harness/verifier/校准/pass^k/轨迹/过程/结果/成本/安全/归因、Agent 安全/威胁/注入/数据流/lethal trifecta/权限/沙箱/审批/审计/供应链/多 Agent/事件/治理、Context Engineering/长上下文/预算/工具结果/子代理隔离/外部状态/跨 session/续跑/约束保留/评估、可观测性/可靠性/静默失败/复合错误/trace/span/事件/超时/重试/幂等/outbox/补偿/租约/fencing/durable execution/事故/发布/回滚、协议/互操作/MCP/A2A/Function Calling/Skill/插件/工具注册/发现/认证/授权/版本/兼容/生态/Agent 身份/支付/市场、Agent 训练/轨迹数据/BC/SFT/RL/工具使用/奖励/verifier/环境/课程/过滤/泛化/安全/许可、Agent 推理/模型/CoT/TTC/路由/成本、Runtime/Harness/执行器/状态/沙箱/资源/容器/调度/并发/长任务/容错/检查点/恢复、应用/代码/研究/网页/办公/数据分析/客服/销售/教育/医疗/法律/金融/科学/机器人/游戏/个人助理/工作流、成本/性能/延迟/吞吐/缓存/预算/多租户/配额/计费/部署/服务/SLA/灰度/回滚、系统设计/架构/面试/决策、前沿/研究/证据/局限/未来/Agent 社会/具身/安全控制/治理，不因现有 17 章或其他册预先缩窄。

## 写法与结构

按第 25 册/第 23 册简介模式重写：

1. 场景开篇：模型说完成但异步任务未完成、工具结果注入、代码只修可见测试、Browser/Computer Use 不可逆/弹窗/重复、Memory 压缩忘约束/泄露、Multi-Agent/Swarm 成本高/合并冲突、长会话 compaction 丢约束/重复步骤、trace 只记最终回答、benchmark 改 verifier/早退/污染、MCP/A2A 协议差异；引出“任务契约—工具/权限—状态/观察—验证—协作—环境—评估—安全—可靠性—协议”。
2. 10 类角色表：Agent 应用/算法、工具/Function Calling/API、规划/上下文/记忆、Agentic RAG/研究/文档/搜索、Code/Browser/Computer Use、Multi-Agent/Swarm/编排、Agent 评估/环境/verifier、Agent 安全/红队/隐私/风控、Agent 可靠性/可观测/SRE/平台、协议/Runtime/产品负责人；每行写“真正要作出的判断”和“用什么检查与证据”。
3. 六个 Agent 习惯 + 13 个可靠性判断示例：模型说完成/工具调用、schema 校验、工具越多、ReAct/计划长、规划/多 Agent、Memory/compaction、Agentic RAG 引用、Code Agent 测试过、Browser/Computer Use 点对、benchmark 高分、Agent 拒答/红队/沙箱、MCP/A2A/Skill/插件、Provider 发布/字段/长任务。
4. “谁适合读，怎样算读完？”：前置、13 条读者结果、完成标准与现有 17 章/272 题关系。
5. 全书任务清单：
   - 统一验收 5 条（任务/状态/工具/权限契约、动作/观察/验证、规划/记忆/上下文/长任务、安全/权限/审计/可靠性、评估/环境/成本/应用）。
   - 第一部分 **A–V 22 组、132 个能力编号**（每组 6 项）：A Agent 基础/范式/任务契约/闭环/系统、B 工具调用/Function Calling/schema/API/参数/执行/回执/异步/幂等、C 工具设计/ACI/工具集/选择/描述/输出/错误恢复、D 规划/任务分解/DAG/ReAct/PAO/静态/动态/混合/ReWOO/LLM Compiler/ToT/Reflexion、E 记忆/状态/上下文/compaction/context editing/读写/冲突/删除/评估、F Agentic RAG/检索/证据账本/多跳/GraphRAG/引用/停止/成本、G Code Agent/仓库/补丁/测试/修复/沙箱/benchmark/长时程、H Browser/Computer Use/GUI/OS/桌面/网页/视觉/DOM/a11y/坐标/动作/状态/不可逆/注入、I Multi-Agent/Swarm/编排/角色/通信/任务图/artifact/workspace/租约/合并/成本/失败 taxonomy/净收益、J 环境/world model/MDP/POMDP/状态/reset/verifier/沙箱/公平比较/长任务恢复/版本、K Agent 评估/Benchmark/污染/隐藏/轮换/harness/verifier/校准/pass^k/轨迹/过程/结果/成本/归因、L Agent 安全/威胁/提示注入/数据流/lethal trifecta/权限/沙箱/审批/审计/供应链/多 Agent/事件/治理、M Context Engineering/长上下文/预算/工具结果/子代理隔离/外部状态/跨 session/续跑/约束保留/评估、N 可观测性/可靠性/静默失败/复合错误/trace/span/事件/超时/重试/幂等/outbox/补偿/租约/fencing/durable execution/事故/发布/回滚、O 协议/互操作/MCP/A2A/Function Calling/Skill/插件/工具注册/发现/认证/授权/版本/兼容/生态/Agent 身份/支付/市场、P Agent 训练/轨迹数据/BC/SFT/RL/工具使用/奖励/verifier/环境/课程/过滤/泛化/安全/许可、Q Agent 推理/模型/CoT/TTC/路由/成本/小模型、R Runtime/Harness/执行器/状态/沙箱/资源/容器/调度/并发/长任务/容错/检查点/恢复、S Agent 应用/代码/研究/网页/办公/数据分析/客服/销售/教育/医疗/法律/金融/科学/机器人/游戏/个人助理/工作流、T Agent 成本/性能/延迟/吞吐/缓存/预算/多租户/配额/计费/部署/服务/SLA/灰度/回滚、U 综合系统设计/架构/面试/评估/安全/协议/训练/运行时/应用交叉与决策、V 前沿/研究/证据/局限/未来/Agent 社会/具身/安全控制/治理。
   - 第二部分：一个 Agent/工具调用项目要留下的 6 类证据表（任务与契约、工具与执行、状态/记忆/上下文、规划/协作/环境、评估/安全/可靠性、文档/协议/部署/证据），区分 Agent 逻辑/工具/规划/记忆/训练项目与环境/评估/安全/运行时/长任务/协议项目。
   - 第三部分：12 类常见 Agent/工具调用现象与责任边界表（模型说完成但任务没完成、schema 过但参数/越权、工具多/选择差、规划/循环/成本、Memory/compaction 忘/冲突/泄露、RAG 引用不支持/旧/越权/注入、Code 测试过但隐藏/规格失败、Browser 点对但重复/越权、Multi-Agent/Swarm 更贵/冲突/共谋、benchmark 作弊/污染、权限/沙箱/注入/泄漏/不可逆、MCP/A2A 不兼容/不安全、长任务/部署成本/恢复不可解释）。
   - 第四部分：5 组 Agent 术语/指标表（任务/工具/规划/记忆/上下文；RAG/Code/Computer Use/Multi-Agent/环境/评估；安全/可靠性/协议/运行时/应用/成本；训练/协议/模型/环境/评估/工具设计；系统设计/接口/部署/证据/责任）。
6. “没有大模型和 API 预算，怎样练习 Agent 与工具调用？”：mock 工具/本地文件/数据库/网页/表格、公开/小模型 Function Calling/工具选择、CDP/Playwright/小型网页/桌面沙箱、代码仓库/隐藏测试/沙箱、任务图/多 worker/Swarm 模拟、mock 环境/verifier/reset/作弊/污染/benchmark、trace/span/幂等/outbox/租约/恢复/长任务/compaction、安全/红队/权限/注入/审批/审计、记录模型/版本/预算/成本/安全/失败。
7. “怎样阅读本书”：现有 17 章路径（1—12 主线、13—15 进阶、16—17 生产化主线）、岗位路径、A–V 查漏、目录链接；保留 17 章/272 题事实（每章 15—18 题）。
8. “与其他书的关系”：与第 1/2/3/4/5/6/7/8/9/10/11/12/13/14/15/16/18/19/20/21/22/23/24 册分工与交叉；本册保留 Agent 与工具调用完整版图，其他册提供模型/数学/训练/部署/评估/安全/数据/推理/协议/运行时实现与判断。
9. “面试题与使用方式”：保留 17 章、每章 15—18 题共 272 题事实与自测建议（任务/状态/工具/权限/验收/失败/恢复/成本/安全/证据）。

## 依据与引用

- 写法依据：第 25 册、第 23 册简介（2026-12-30 版本）。
- 本册旧简介、目录、`写作规范/全套书不同册的章节大纲结构/book-17-agent-tool-use/总纲.md`、17 章正文与既有 `research/book-17-agent-tool-use/` 记录（含 book17-full-book-refinement-2026-12-24.md、book17-deepening-2026-12-24.md、book17-otel-genai-2026-12-25.md、各章证据记录）。
- 2026-12-30 做了 8 组 WebSearch，用于确认 MCP/A2A 协议、OSWorld/Computer Use、Context Engineering 分层、Swarm/路由稳定性、Agent 威胁规则、trace/可观测、benchmark 防作弊/harness、轨迹训练等版图信号，结果记入 `research/book-17-agent-tool-use/book-17-intro-2026-12-30.md`；未采用社区/厂商/会议/论文中的分数/任务数/成本/延迟/规则数/产品结论为通用保证。
- **题量修正**：旧简介/目录曾写“8 题/章、共 136 题”，但 2026-12-25 全册精修后正文各章实际为 15—18 题（15/16/16/16/18/16/16/16/16/16/18/15/16/16/16/15/15），合计 **272 题**；本轮已核对正文并据实改写简介，目录/其他页若仍写 136 需后续同步（本轮未改目录）。

## 校验

- 简介约 3.43 万字符（34,260）、416 行、1 个 H1；A–V 共 132 个能力编号唯一且每组 6 项；7 张表格列数一致；内部链接 `目录.md` 有效；`git diff --check` 通过。
- 核对正文 17 章文件、272 道面试题，与简介一致；未改正文/目录/总纲；未重建 PDF；未运行工具/环境/训练实验。

## 遗留与后续

1. 现有 17 章与总纲已覆盖工具/规划/记忆/RAG/Code/Browser/Computer Use/Multi-Agent/评估/安全/环境/Swarm/发布/上下文/可观测主线，但新简介按书名扩展为 A–V 132 项完整版图；以下主题在旧稿中较薄弱或仅零散出现，后续需逐项核对并同步总纲/目录/章节：MCP/A2A/Skill/插件/工具注册/认证/授权/版本/互操作/生态、Agent 身份/支付/市场/激励、工具设计/ACI/工具集选择评测、上下文五层模型/跨 session/续跑/约束金丝雀、长任务/compaction/错误累积/恢复、Runner/Runtime/Harness/沙箱/资源/租约/fencing/durable execution、Agent 轨迹训练/BC/SFT/RL/奖励/verifier/环境、应用/行业/成本/ROI/责任、Agent 社会/经济/安全控制/治理前沿等。
2. 132 项与现有 17 章的逐项映射尚未建立；若新简介作为核心锚点，应补章节/题组映射和覆盖缺口表。
3. 目录/封面/其他索引若仍写“136 题/8 题章”需与正文 272 题同步；旧稿中的模型/协议/框架/benchmark/成本/延迟/安全/版本事实需按目标日期与条件复核；简介不构成协议/安全/法律认证。
