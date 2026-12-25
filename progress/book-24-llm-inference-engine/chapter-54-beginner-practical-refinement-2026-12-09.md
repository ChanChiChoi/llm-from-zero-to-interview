# 第五十四章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：持续落实从第六册开始向后精修的目标：小白读者能顺着请求路径理解异步 serving，具备与资深项目工程师面试官讨论状态所有权、队列、取消、背压和架构取舍的能力；采用平铺直叙和实战讲解。
- 范围：仅直接替换第二十四册第五十四章正文并保留原有章节锚点；本轮不以旧 progress 状态决定任务范围。

## 诊断与写作决定

旧稿覆盖 API server、tokenizer、engine、输出通道、背压、cancel、admission control、执行模型和 benchmark，但有几处容易让初学者过度泛化：把拆组件与异步调度混成一件事，把所有状态都归 engine 单独拥有，认为慢客户端只需添加 output queue 即可隔离，以及给出未经测量的同步/异步性能数字。

正文从一个“GPU forward 不是瓶颈、但 CPU/输出工作造成空档”的排障情景开始。区分职责拆分与 async scheduling；解释有界队列满时 put 会等待，队列若在关键路径仍可能把背压传回 engine；将状态 owner 按 API、tokenizer、engine、output 域分别说明；补充请求代次、迟到输出、幂等取消和设备安全释放边界。

将线程、进程和 asyncio 的选择写成由 profiling 和实现特性决定的工程判断；bench 对比通过假设、trace 和队列数据验证，不保留虚构的毫秒案例。正文保留 54.0–54.21 与所有子标题锚点。

## 研究与证据

- 本轮来源、版本和未验证项：[研究记录](../../research/book-24-llm-inference-engine/book24-async-serving-architecture-evidence-2026-12-09.md)。
- 复核当前 vLLM V1 架构和 async scheduling、AsyncLLM admission/abort、Python asyncio Queue 有界与线程安全语义，并查看 SGLang server 组件结构。
- 没有运行 serving engine、压测、GPU 调度或取消/慢客户端实验；没有验证 async scheduling 的具体吞吐收益、队列配置、IPC 成本或故障恢复。

## 修改与校验

- 直接替换 book-24-llm-inference-engine/chapters/54-把同步engine-loop升级成异步serving架构.md。
- 正文与已确认章节大纲的 54.0–54.21 和子标题锚点逐项一致（33/33）；研究记录本地链接存在；tilde 代码围栏成对；无行尾空格；git diff --check 通过。
- 未运行自动化测试或 PDF 构建；示例架构与消息流用于讲解职责边界，不声称为任何框架的逐行实现。
- 没有改动目录、大纲或其他配套章节。

## 后续

继续按章节顺序精修第五十五章及之后章节；本记录只确认第五十四章正文修改，不代表本册或后续书册完成。
