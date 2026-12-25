# 第十二册第十章：System Design 面试实战化精修

## 本轮判断

本轮完整复读第十章正文，并以《目录.md》中第十章的章节契约核对范围与读者产物。没有用旧审阅记录决定是否跳过。本章已覆盖服务契约、组件与状态边界、容量、安全、可靠性、评估和故障复盘；主要理解断点是部分公式先于具体任务出现，读者尚未看到公式在真实系统里要回答什么。

按模块 02 的锚点要求，采用合同与票据助手作为贯穿场景，将若干局部账本、请求 trace、权限撤销路径和配对评估例子与公式结合；不改章节中心思想、标题或顺序。

## 正文修改

直接修改 `book-12-career-interview-playbook/chapters/10-system-design面试.md`：

- 在工作量、token 负载、端到端延迟、Little 定律、上下文预算和 KV Cache 公式前加入具体请求、负载和显存账本；把容量结果连到 prefill/decode worker 测量条件。
- 将有效 token loss、Recall@k、RRF、权限读取、引用支持、视觉 token 成本、配对评估、安全率、成功任务成本和重试放大改成实例先行、公式归纳、条件与边界收尾。
- 按同一外部请求的工作量重新计算 token 示例：每秒 10 个请求、70% 简单查询（2,300 token/请求）、30% 复杂查询（8,000 token/请求）对应 40,100 token/s；内部模型调用率为 16 次/s。修正了原稿中的算术错误，并澄清 trace 已含重试时不得重复乘重试放大系数。
- 更新 OpenAI Agents runtime、Agent 评估和 Evals 迁移事实，核对日期为 2026-12-02；更新 OpenTelemetry GenAI span 对敏感内容默认不采集的说明。
- 收紧 LLM judge rubric 研究的适用范围到 HealthBench 及论文实验设置。

## 研究与验证

新证据记录：`research/book-12-career-interview-playbook/book12-chapter10-system-design-interview-evidence-2026-12-01.md`。Evals、Agents、Agent evals 和 OpenTelemetry 时效性页面于 2026-12-02 复核。论文与厂商/标准页面的支持范围已写入研究记录；教学负载与计算值不冒充线上观测。

完成的静态检查：

- `git diff --check` 通过。
- 对照原章节标题，无第十章标题增删或重排。
- 全章代码围栏共 112 个 marker，成对闭合；逐式检查 33 个 `math` 围栏的对象定义、计算口径、公式与例子的一致性及适用条件，行内 `$` 定界符逐行成对。
- 章节没有相对 Markdown 链接；新增外部来源均为可直接定位的论文或官方页面。
- 复核本轮主要算术：token 吞吐、延迟总和、KV Cache 二进制容量、配对差异、RRF 名次分数、安全率及 prefill/decode 冗余数。
- 未运行 Python 代码或测试。公式的目标平台视觉渲染未检查；只确认了源码，不能记为 GitHub 或 PDF 渲染通过。

## 后续

本章标题结构与章节契约未改变。继续从第十二册第十一章往后检查和精修，不以本章完成作为全书 goal 的完成条件。
