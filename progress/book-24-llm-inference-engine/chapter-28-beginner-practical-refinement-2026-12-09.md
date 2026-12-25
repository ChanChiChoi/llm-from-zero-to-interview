# 第 28 章 RadixAttention 与 Prefix Sharing：面向小白的实战精修

日期：2026-12-09  
目标文件：`book-24-llm-inference-engine/chapters/28-radixattention与prefix-sharing.md`

## 本次修改

- 直接重写原章节正文，保留原有 28.0–28.34 共 35 个二级标题及顺序。
- 用退换货助手和重复业务规则做主例子，依次解释共享前缀、prefill 收益、树结构、最长前缀匹配、split/insert、KV 生命周期、调度影响和排障。
- 把算法伪代码和长串抽象序列改为简短路径图、职责表、故障现象和验证步骤，突出可操作的工程判断。
- 根据当前官方资料校正口径：匹配粒度受 page size/backend 限制；vLLM APC 同样提供前缀 KV 复用，比较以实现和工作负载为准；SGLang 淘汰候选受可回收叶子与运行请求保护约束；session 引用是软保护；多模态需要检查媒体身份。
- 新增研究证据记录：`research/book-24-llm-inference-engine/book24-radixattention-prefix-sharing-evidence-2026-12-09.md`。

## 验收

- 与 `HEAD` 中原章节比对，35 个 H2 标题完全一致、顺序一致。
- Markdown 代码围栏成对；无公式分隔符、无行尾空白。
- 章节 6 个 Markdown 链接中，唯一的本地链接指向已存在的研究证据文件。
- `git diff --check -- book-24-llm-inference-engine/chapters/28-radixattention与prefix-sharing.md` 通过。
- 未运行测试、推理、基准测试或 PDF 构建。

## 资料边界

官方 SGLang/vLLM 文档与 SGLang 当前主分支源码于 2026-12-09 核对。文档和主分支会变化；章节把 page size、cache key、淘汰策略和 session cache 标为部署相关信息，没有将论文或单项命中率泛化成性能保证。
