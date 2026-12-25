# 第 22 册第 47 章精修记录：工具协议与能力形态的比较

日期：2026-12-08

## 精修方向

保留 02a 确认的七个知识锚点，围绕“查询订单并按规则申请退款”重写正文。读者从真实任务开始，先区分各形态描述的对象和层次，再沿一次请求看消息/状态合同、发现与执行、身份授权、副作用和跨协议转换，最后据任务约束做选择并判断比较证据的口径。

## 旧稿理解断点

旧稿已覆盖 Function Calling、MCP、A2A、Agent Skills、Workflow、Plugin、Action 与 Connector 的主要差异，并含产品文档和版本引用；但开头较快进入大表和协议名词，后续按对象分段重复退款场景，读者不易跟住同一请求怎样从模型到外部服务、谁保存任务状态、何时授权和副作用真正发生。Microsoft Connector 的读写权限也需按当前产品页面及宿主体验表述，避免从概览词条推断固定能力。

## 重写安排与锚点覆盖

- 47.1 先用退款任务区分 API 调用表达、开放协议、程序指引、业务编排和产品集成层。
- 47.2 追踪 Function Calling 往返、MCP Tool/Resource/Prompt、A2A Message/Task/Artifact、Skill 与 Workflow 各自承载的状态。
- 47.3 按“发现候选—选择—校验—执行—返回—持久化”说明责任，并用 Microsoft Synced/Federated Connector 作为有版本边界的产品实例。
- 47.4 将可见、可请求、已认证、获业务授权和副作用已提交分开讲清。
- 47.5 用少量常见适配映射说明 Task 状态、资源/提示、来源/时效和审批语义可能怎样丢失，以及适配层需补回什么。
- 47.6 从真实需求约束选择形态，并给出可用于面试讨论的设计表达。
- 47.7 固定规范/API/产品版本证据口径，说明 MCP 与 A2A 可组合、并非同一层面的替代品。

## 研究与编辑状态

已重新查阅 OpenAI Function Calling 与 GPT Actions 文档、MCP 2026-07-28 架构和服务器能力页、A2A 固定版本规范、Agent Skills 格式规范、Anthropic workflow/agent 工程文章及 Microsoft Copilot Connector 文档。证据与适用边界另记于 `research/book-22-tool-protocol-ecosystem/book22-ch47-tool-protocol-capability-shapes-evidence-2026-12-08.md`。

当前状态：正文重写与验收进行中。

## 验收状态

- 直接替换原章节文件，七个 H2 锚点与当前 02a 文件逐字一致。
- 复读正文后确认：Function Calling、MCP、A2A、Agent Skills、Workflow 与产品级 Plugin/Action/Connector 均按对象和责任层次比较；退款场景贯穿消息/状态、发现/执行、授权/副作用、映射损失和选型。
- 对本轮涉及的 MCP 2026-07-28、A2A 固定标签文件、OpenAI Function Calling/GPT Actions、Agent Skills、Anthropic 工程文章与 Microsoft Connector 当前文档进行了联网核查；版本差异、产品范围和产品实现边界均在研究记录或正文说明。
- 静态 Markdown 检查：锚点与大纲一致（7 项）、代码围栏平衡、本章未发现失效本地链接；`git diff --check` 对本章、研究记录和进度记录通过。
- 本章没有公式或代码交付，不需执行公式渲染或代码运行检查；未执行构建或测试套件。
- 第 47 章本轮正文精修完成；不代表第 22 册或全书精修完成。
