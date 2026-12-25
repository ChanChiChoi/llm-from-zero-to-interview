# 第 33 章面向初学者与实战面试精修记录（2026-12-09）

- 正文文件：book-24-llm-inference-engine/chapters/33-sglang和vllm的架构对比.md
- 研究记录：research/book-24-llm-inference-engine/book24-sglang-vllm-comparison-evidence-2026-12-09.md
- 处理方式：直接替换原章节正文；没有新增精修稿目录或另存章节。
- 本次没有读取旧 progress 来决定跳过内容。

## 精修重点

- 保留原正文全部 24 个标题和大纲 23 个编号锚点，顺序不变。
- 用客服 FAQ、RAG、多轮订单 Agent 三类请求串起共同 serving 路径和选型问题。
- 更新已经过时的功能二分：两套系统当前都覆盖结构化输出、工具调用、prefix cache 和多种 speculative decoding；将差异落到实现思路、具体版本和负载条件。
- 用实际决策步骤解释 PagedAttention 与 RadixAttention 的关注点、cache hit 条件、scheduler 和公平对照测试。
- 面试部分改成能解释系统职责、提出验证方法并说明边界的口语答案；避免背框架排名。
- 正文无公式开篇；通过请求路径、表格和客服任务平铺解释。

## 静态验收

- 与章节原始文件逐条比较：H1/H2 标题一致。
- 与大纲逐条比较：23 个编号锚点一致。
- Markdown 围栏平衡；行内代码标记平衡；公式标记为零；无行尾空格。
- 执行 git diff --check。
- 未运行测试、推理、基准或 PDF 构建。

## 后续

- 继续第三十四章及后续内容；本章完成不代表 Book 24 完成，也不代表用户设定的 Book 6 之后精修目标结束。
