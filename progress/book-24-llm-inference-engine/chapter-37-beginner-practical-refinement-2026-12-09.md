# 第 37 章《PD 分离的系统架构》精修记录

- 日期：2026-12-09
- 正文文件：`book-24-llm-inference-engine/chapters/37-pd分离的系统架构.md`
- 方向：面向初学者，以一次请求为主线，使用平铺直叙和工程操作语言；保留全部已定章节锚点，强化状态交接、容量、故障清理、指标和面试表达。

## 旧稿问题与修订决策

- 旧稿组件与故障点覆盖充分，但多处把实现策略写成通用要求，例如 Decode 必须提前预留 KV slot、固定首 token 所属阶段，以及旧版 SGLang Model Gateway 参数。
- 以 client 请求从接入、Prefill、KV handoff、Decode、流式返回到取消/清理为主线重写；将 Router、worker、transfer backend 的责任与状态交接放入具体流程。
- 把 Decode 预留时机、bootstrap 部署形态、push/pull、首 token 归属和异构 KV layout 明确为依赖实现/版本的设计选择。
- 加入状态和 metadata 表、失败清理路径、阶段指标、容量/反压检查、评审表、面试回答与实践练习；不使用公式开篇。
- 保留原 H1、全部 44 个章节锚点及章节先后顺序；直接替换正文，没有新增精修稿目录。
- 当前实现事实和研究证据边界记录于 `research/book-24-llm-inference-engine/book24-pd-system-architecture-evidence-2026-12-09.md`。

## 校验

- 检查章节 H1/H2 与大纲中的 H1/章节 H3 锚点一致。
- 检查 Markdown 围栏成对、外链格式、空白和本地链接。
- 运行 `git diff --check` 检查本次修改文件。
- 未运行服务、测试、性能测量或 PDF 构建。
