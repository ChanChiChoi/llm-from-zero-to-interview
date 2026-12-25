# 第二十二册第 36 章精修记录

## 本轮诊断与范围

- 任务类型：中心不变重写，直接修改原章节文件；保留有效 02a 的 36.1–36.6 标题与中心思想。
- 旧稿有会议跟进案例、Manifest 层次表、产品组合和发布验收，实践素材充分；但 Microsoft 清单、API/MCP Action 与远端服务的关系多次交叉解释，OpenAI Hook 能否运行的段落引用了已更新且曾存在措辞不一致的材料，容易让新读者把打包、部署、安装、认证和业务授权看成一个步骤。
- 本轮重点是用同一会议跟进任务贯穿“包—Action—服务”，刷新产品合同，并按实际发布链路说明每层的作用和验证范围。

## 写作决定

- 36.1 先用表格解释 package、Action/Tool、服务各自负责什么，再沿 `find_attendees`/`save_draft` 跑一遍请求。
- 36.2 说明 Manifest 是某层对象的说明文件，使用 Microsoft 当前文档解释 app package、Declarative Agent、API/MCP plugin manifest 和服务之间的引用关系，并区分 package-level `agentConnectors` 路线。
- 36.3 以“缺流程、缺实时数据/动作、需要编辑确认 UI”作为 Skill、MCP Server 和 UI 的组合决策依据，强调先选满足任务的最小组合。
- 36.4 更新 OpenAI Hook 行为：Hook 需在目标 Runtime 可用，安装/启用不自动信任；刷新 Microsoft 包内连接声明和远端 Server 独立部署的边界，不再保留过时的文档冲突说明。
- 36.5 将产品对照日期更新至 2026-12-08；区分 OpenAI 分发包、Microsoft 外层 app package、Declarative Agent 的 API/MCP plugin action 及 package-level Connector。
- 36.6 将发布步骤写为目标体验、组件依赖、清单引用、测试环境、准确版本安装和端到端证据；覆盖读写权限、拒绝操作、数据缺失与服务超时。
- 未增加公式、代码或标题层级。

## 研究依据

- 研究证据：[Plugin、Action 与服务边界](../../research/book-22-tool-protocol-ecosystem/book22-ch36-plugin-package-action-service-boundary-evidence-2026-12-08.md)。
- 核验 OpenAI Plugin architecture/Skills/package 文档、Microsoft 365 Copilot Plugin overview、manifest schema、MCP/API plugin、package、Cowork、remote MCP 配置和 validation 文档。
- 本轮依据 2026-12-08 的官方在线页面更新正文；区分产品路线、manifest 层次、运行时和服务部署，不将单一产品术语推广为标准。

## 验收

- 正文标题与有效 02a 的 36.1–36.6 一致；已检查 12 个 Markdown 链接、相对链接目标、Markdown 围栏、行尾空白和最终换行，均通过。
- 正文的限定范围 `git diff --check` 通过；研究和进度记录的行尾空白/最终换行检查通过。
- 未安装 Plugin、连接服务、运行 Hook、打包 ZIP 或执行发布验证。
