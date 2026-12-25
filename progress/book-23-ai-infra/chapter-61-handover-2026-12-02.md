# 第61章交接记录（2026-12-02）

## 完成内容

- 重写 book-23-ai-infra/chapters/61-frontier-model-capacity-planning.md，删去重复段落、无来源的容量数字和重复的容量门槛表述。
- 补齐对应章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/61-frontier-model-capacity-planning.md。
- 新增 research/book-23-ai-infra/book23-frontier-model-capacity-planning-2026-12-02.md，记录版本化官方文档、论文、教学来源及边界。
- 内容覆盖服务容量边界、模型/工作负载/SLO 输入、权重与显式 KV 估算、每卡资源账本、prefill/decode 测量、MoE 和混合架构、admission、发布故障余量、证据等级及示例。

## 校验

- 正文与章节契约的 14 个编号小节标题逐项一致。
- 检查了数学围栏数量、美元定界符数量；Worked example 的 KV 字节计算复核为 262,144 bytes/token、9.0 GiB/request。
- 搜索确认旧稿中的 40 倍、100 GiB 等无证据例子已移除。
- git diff --check 通过。
- 本章没有新增代码。公式源格式与计算已检查；没有调用 PDF 或其他目标平台预览，因此公式视觉渲染尚未验证。
- 按任务要求未检查或构建 PDF。

## 研究依据

研究细节和适用边界见 research/book-23-ai-infra/book23-frontier-model-capacity-planning-2026-12-02.md。主要来源是 vLLM stable 优化文档、Transformers v5.15.0 KV cache 文档、DistServe OSDI 2024 论文以及两篇用于教学组织的工程文章。所有引擎特性均按来源版本限定；没有真实模型或硬件实测，也没有从示例推导生产容量承诺。

## 后续

继续完整修订第62章，再修第63章、六份配套指南、简介/目录与全册交叉链接并做 Book23 全面收尾。Book23 完成前不开始 Book24；不读取旧 progress；不处理 PDF。
