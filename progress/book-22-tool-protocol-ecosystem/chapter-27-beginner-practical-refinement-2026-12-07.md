# 第二十二册第 27 章精修记录

## 本轮范围

- 任务类型：中心不变重写，直接修改原章节文件。
- 正文依据：本章原文、有效 02a 章节设计，以及章节正文编写、研究证据、技术呈现和验收规范。
- 核心教学目标：让初学者沿着“询问—提交材料—等待补充—完成审核—再发起后续工作”的流程，讲清 Message、Task、ID、状态和 Task history 的区别，并能解释业务上的实际责任。

## 写作决定

- 保持 02a 设计的 27.1–27.5 标题、顺序和主题。
- 以供应商证书审查贯穿章节，先用场景解释 Message 与可跟踪 Task，再介绍标识和状态。
- 保留 A2A v1.0.1 的完整 TaskState 集合，但按受理/处理中、等待条件、终态和未知值分组解释。
- 明确 `AUTH_REQUIRED` 的规范含义与任务内获取凭证/人工授权场景；不把状态名简化成“登录失败”。
- 说明终态不能重启、后续工作使用新 Task；说明 `contextId`/`referenceTaskIds` 是关联机制，不是完整记忆。
- 讲清 Task history 的可选性、`historyLength` 上限及断流后的事件缺失边界，提示审计保留需应用另行设计。

## 研究依据

- 研究记录：[A2A Task 生命周期与多轮交互证据](../../research/book-22-tool-protocol-ecosystem/book22-ch27-task-lifecycle-multiturn-evidence-2026-12-07.md)。
- 核对 A2A v1.0.1 Specification 的 Message/Task 返回、TaskStatus/TaskState、标识语义、多轮交互、任务内授权、终态和 Task history；核对官方 Life of a Task 指南。

## 验收

- 正文 27.1–27.5 标题与有效 02a 顺序一致。
- 本章及进度/研究记录的 Markdown 围栏、相对链接、行尾空白检查通过；`git diff --check` 通过。
- 未运行协议客户端、状态机、测试套件或 PDF 构建；未声称某一实现已经通过 A2A 互操作验证。

## 状态

正文已依据 02a 锚点重写，静态文档检查通过。真实接入仍需确认对端状态行为、任务保留策略、更新投递、业务授权及审计合同。
