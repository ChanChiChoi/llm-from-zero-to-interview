# 第二十册简介重写（2026-12-30）

## 范围与缘由

- 用户消息（本册原话第 1 条，2026-12-30）：按书名定位、不预设其他范围；只要属于 Agent Harness 与 Coding Agent Runtime 的内容都纳入；按第 25 册/第 23 册简介模式重写第 20 册，并提醒需要联网搜索。
- 本轮只改读者侧 `book-20-agent-harness-runtime/简介.md`；总纲、目录、正文及其他册未动。
- 按《Agent Harness 与 Coding Agent Runtime》书名完整定位：覆盖 Harness/Runtime 基础/职责/架构/任务闭环、Coding Agent 工作流/仓库探索/计划/小步修改/验证/交接、模型适配/Provider API/Responses/Gemini Interactions/Claude thinking/OpenAI-compatible/思考状态/流式/工具调用、上下文构建/预算/压缩/Context Folding/Compaction/记忆/跨 session/持久 workspace、Tool Registry/工具系统/schema/发现/版本/权限/评测、文件系统/workspace/代码编辑/patch/diff/Git/worktree/并发/回滚、终端/命令/进程/资源/网络/凭据/沙箱/取消/输出/退出码、权限模型/身份/授权/确认/最小权限/审批/策略/黑名单/审计/多租户、沙箱/隔离/容器/VM/microVM/OS/网络/文件/资源/逃逸/安全、状态/会话/任务/run/step/event/checkpoint/持久执行/lease/fencing/CAS/幂等/恢复、长任务/中断/超时/重试/取消/并发/worker/旧 worker/对账/扫描/故障注入、Trace/日志/事件/span/artifact/replay/可观测性/OTel/隐私/采样/成本/告警、Evaluation Harness/任务/环境/verifier/隐藏/轮换/污染/作弊/harness-aware/pass^k/统计/复现、安全/提示注入/间接注入/工具/文件/终端/仓库/依赖/供应链/密钥/数据泄漏/红队/治理、MCP/A2A/协议/工具/Agent 注册/发现/网关/身份/授权/策略/互操作/版本/兼容、Coding Agent 产品 Claude Code/OpenCode/Codex/Cursor/Aider/SWE-agent/OpenHands/公开证据/版本/未知、系统设计/架构/组件/状态/部署/扩展/多租户/SLO/成本/容量/可用性/回滚、故障排查/失败模式/并发编辑/错误成功/回执丢失/最早偏离/证据/恢复/回归、上下文折叠/记忆治理/任务状态/约束保留/来源/版本/未知副作用/评估、Provider 状态合同/Responses/OpenAI 兼容/Gemini Interactions/Claude thinking/字段/stream/store/background/限流/计费/路由/边界、多 Agent/Swarm runtime/任务图/worker/workspace 隔离/artifact/merge/租约/预算/取消/评估、未来/前沿/研究/证据/局限/工具生态/开发者体验/企业/安全/治理/职业/学习，不因现有 24 章或其他册预先缩窄。

## 写法与结构

按第 25 册/第 23 册简介模式重写：

1. 场景开篇：Agent 界面显示完成但测试只覆盖可见/改测试/绕过权限、文件并发覆盖、终端宿主机删除/外网/凭证、MCP 返回恶意指令、上下文压缩忘约束/旧 worker 继续写、外部动作已发生回执丢失重复、Provider 状态/任务状态混淆、checkpoint JSON 无法恢复、benchmark 改 verifier/早退/作弊、trace 只记最终回答、公开产品行为被当内部架构；引出“任务契约—上下文/状态—提议—策略/权限—执行—外部结果—证据/验收—恢复/评估/安全—系统”。
2. 10 类角色表：Coding Agent/Runtime/Harness、工具/执行器/平台、文件/代码编辑/终端/沙箱、上下文/记忆/状态/长任务、评估/可观测/可靠性、安全/权限/供应链/红队、协议/Provider/API 集成、产品/开发者工具/IDE/CLI、架构/系统设计/技术负责人、开源维护/文档/研究者/采购；每行写“真正要作出的判断”和“用什么检查与证据”。
3. 六个 Runtime 习惯 + 10 个可靠性判断示例：API 200/tool call、schema 校验、checkpoint JSON、上下文压缩/Context Folding/Compaction、Provider 状态合同、benchmark/pass@1、权限/审批/沙箱、公开产品行为推断内部架构、Harness 多组件/多 Agent/Swarm 越多越先进、追新 API/功能/工具。
4. “谁适合读，怎样算读完？”：前置、14 条读者结果、完成标准与现有 24 章/240 题关系。
5. 全书任务清单：
   - 统一验收 5 条（任务/状态/事实来源/责任边界、动作/权限/副作用/回执/验收、状态/长任务/并发/恢复/上下文、评估/可观测/安全/回退、协议/Provider/产品/系统/部署边界）。
   - 第一部分 **A–V 22 组、132 个能力编号**（每组 6 项）：A Harness/Runtime 基础/职责/架构/任务闭环、B Coding Agent 工作流/仓库探索/计划/小步修改/验证/交接、C 模型适配/Provider API/Responses/Gemini Interactions/Claude thinking/OpenAI-compatible/思考状态、D 上下文/预算/压缩/Context Folding/Compaction/记忆/跨 session/持久 workspace、E Tool Registry/工具系统/schema/发现/版本/权限/评测、F 文件系统/Workspace/代码编辑/Patch/Diff/Git/Worktree/并发/回滚、G 终端/命令/进程/CWD/解释器/网络/凭据/资源/沙箱/取消/输出、H 权限模型/身份/授权/确认/最小权限/审批/黑名单/审计/多租户、I 沙箱/隔离/容器/VM/microVM/OS/网络/文件/资源/逃逸/安全、J 状态/会话/任务/Run/Step/Event/Checkpoint/持久执行/Lease/Fencing/CAS/幂等/恢复、K 长任务/中断/超时/重试/取消/并发/Worker/旧 Worker/对账/扫描/故障注入、L Trace/日志/事件/Span/Artifact/Replay/可观测性/OTel/隐私/采样/成本/告警、M Evaluation Harness/任务/环境/Reset/Verifier/隐藏/轮换/污染/作弊/Harness-Aware/Pass^k/统计/复现、N 安全/提示注入/间接注入/工具/文件/终端/仓库/依赖/供应链/密钥/数据泄漏/红队/治理、O MCP/A2A/协议/工具/Agent 注册/发现/网关/身份/授权/策略/互操作/版本/兼容、P Coding Agent 产品 Claude Code/OpenCode/Codex/Cursor/Aider/SWE-agent/OpenHands/公开证据、Q 系统设计/架构/组件/状态/部署/扩展/多租户/SLO/成本/容量/可用性/回滚、R 故障排查/失败模式/并发编辑/错误成功/回执丢失/最早偏离/证据/恢复/回归、S 上下文折叠/记忆治理/任务状态/约束保留/来源/版本/未知副作用/评估、T Provider 状态合同/Responses/OpenAI 兼容/Gemini Interactions/Claude thinking/Stream/Store/Background/路由、U 多 Agent/Swarm Runtime/任务图/Worker/Workspace 隔离/Artifact/Merge/租约/预算/取消/评估、V 未来/前沿/研究/证据/局限/工具生态/开发者体验/企业/安全/治理/职业/学习。
   - 第二部分：一个 Harness/Runtime/Coding Agent 项目要留下的 6 类证据表（任务与契约、上下文与状态、工具与执行、观测与评估、安全与协议、产品/系统/部署），区分 Runtime/工具/文件/终端/上下文/状态项目与评估/安全/协议/产品/系统/部署项目。
   - 第三部分：13 类常见 Harness/Runtime 现象与责任边界表（模型说完成/API 200/工具调用但任务没完成、schema 过但参数/越权/注入、工具多/描述差/选错/上下文膨胀、文件/并发编辑覆盖/错文件/冲突、终端误删/外网/凭证/沙箱逃逸/挂起、上下文压缩/folding 后忘约束/旧事实/泄露、checkpoint 保存但恢复重复/丢副作用/旧 worker、上下文/状态/API 状态/workspace 事实混用、benchmark 高分但作弊/换 harness 掉、权限/审批/沙箱有但注入/越权/泄漏/事故、MCP/A2A/兼容 API 对接但协议/状态/权限/版本错、多 Agent/Swarm/长任务更贵/冲突/旧 worker/无法复盘、产品公开行为/文档/一次 demo 被当内部架构）。
   - 第四部分：5 组 Harness/Runtime 术语/指标表（Harness/Runtime/工具/文件/终端/权限/沙箱；状态/上下文/压缩/长任务/Trace/评估；协议/Provider/产品/部署/成本/安全；长任务/多 Agent/部署/企业/安全/证据边界；接口/预算/服务/监控/决策）。
6. “没有大集群和产品版本，怎样练习 Agent Harness 与 Coding Agent Runtime？”：最小 Harness/Runtime 实现、workspace/小 Git/MPL/测试/隐藏测试/并发/回滚、受限终端/沙箱/网络/凭据/超时/取消、状态/checkpoint/幂等/CAS/lease/fencing/旧 worker/回执丢失/对账/恢复故障注入、上下文/压缩/folding/跨 session/约束金丝雀、eval harness 隐藏/轮换/哈希/轨迹/pass^k/污染/作弊、trace/OTel/replay/脱敏/采样/成本、MCP/A2A/注册/发现/网关/认证/授权 mock、公开产品/Provider 文档对比、记录版本/来源/事实/观察/推断/未知/边界。
7. “怎样阅读本书”：现有 24 章路径（1—10 核心、11—14 产品/协议、15—19 综合/长任务/评估、20—24 Provider 合同）、岗位路径、A–V 查漏、目录链接；保留 24 章/240 题事实。
8. “与其他书的关系”：与第 1/2/3/4/5/6/7/8/9/10/11/12/13/14/15/16/17/18/19/21/22/23/24 册分工与交叉；本册保留 Harness/Runtime 完整版图，其他册提供模型/数学/训练/部署/评估/安全/数据/推理/Agent 行为/产品/现场排障/协议实现与判断。
9. “面试题与使用方式”：保留 24 章、每章 10 题共 240 题事实与自测建议（任务/状态/事实来源/提议/策略/权限/副作用/回执/验收/上下文/恢复/评估/协议/边界）。

## 依据与引用

- 写法依据：第 25 册、第 23 册简介（2026-12-30 版本）。
- 本册旧简介、目录、`写作规范/全套书不同册的章节大纲结构/book-20-agent-harness-runtime/总纲.md`、24 章正文与既有 `research/book-20-agent-harness-runtime/` 记录（含 2026-12-25 复核、OpenTelemetry GenAI 迁移、产品/API/协议/各章证据与 2026-12-07 记录）。
- 2026-12-30 做了 8 组 WebSearch，用于确认 Harness 产品/策略、工具注册/权限/沙箱、长任务 checkpoint/lease/fencing、CompactionBench、eval 防作弊/隐藏/hash/pass^k、MCP/A2A 注册/网关、OTel/GenAI trace、Gemini Interactions thinking/signature 等版图信号，结果记入 `research/book-20-agent-harness-runtime/book-20-intro-2026-12-30.md`；未采用产品/厂商/会议/论文中的会话/调用/性能/功能/字段/版本为通用事实。

## 校验

- 简介约 3.78 万字符（37,812）、412 行、1 个 H1；A–V 共 132 个能力编号唯一且每组 6 项；7 张表格列数一致；内部链接 `目录.md` 有效；`git diff --check` 通过。
- 核对正文 24 章文件、每章 10 题共 240 题，与简介一致；未改正文/目录/总纲；未重建 PDF；未运行 Runtime/工具/终端/沙箱/模型/产品实验。

## 遗留与后续

1. 现有 24 章与总纲已覆盖 Harness/Runtime、Coding Agent 工作流、工具/文件/终端/权限/沙箱/上下文/trace/eval、长任务 checkpoint/context folding/harness-aware、公开产品/协议和 Provider 状态合同，但新简介按书名扩展为 A–V 132 项完整版图；以下主题在旧稿中较薄弱或仅零散出现，后续需逐项核对并同步总纲/目录/章节：工具注册/发现/网关/认证/授权/多租户、文件并发/worktree/patch 冲突、终端/沙箱逃逸/网络/凭据/资源、状态/Checkpoint/lease/fencing/CAS/旧 worker/对账/崩溃恢复、长任务/重试/取消/人工等待/故障注入、trace/OTel/隐私/采样/成本、eval 防作弊/hash/隐藏/轮换/pass^k/轨迹/中间动作、上下文折叠/记忆治理/约束保留、MCP/A2A/协议/版本/兼容、多 Agent/Swarm 协作 Runtime、系统设计/部署/扩展/多租户/SLO/成本/回滚、开源产品/Provider 版本/未知/证据等。
2. 132 项与现有 24 章的逐项映射尚未建立；若新简介作为核心锚点，应补章节/题组映射和覆盖缺口表。
3. 旧稿中的产品/API/协议/模型/版本/字段/状态/成本/性能/benchmark/会话事实需按目标日期与条件复核；简介中的分类与术语是覆盖地图，不构成产品兼容/安全/合规/认证/法律意见。
