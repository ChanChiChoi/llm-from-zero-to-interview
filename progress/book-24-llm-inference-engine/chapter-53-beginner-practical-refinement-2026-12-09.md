# 第五十三章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：持续落实从第六册开始向后精修的书系目标：让小白读者能用具体请求、trace 和指标解释 serving engine 的行为，读后能与资深项目工程师面试官讨论测量边界、瓶颈判断、实验公平性和调参取舍；采用平铺直叙、偏工程实践的讲解方式。
- 范围：仅直接替换第二十四册第五十三章正文，保留既定章节锚点；不使用旧 progress 状态决定精修范围。

## 诊断与写作决定

旧稿覆盖了指标、trace、workload、到达模式、参数扫描、调参建议和报告模板，但从概念定义和长代码开始，容易让读者误以为指标缩写有统一口径。旧文还把 open-loop 泛化为更接近线上，把请求生成器简化为单一到达模型，并提供未经本地验证的具体 workload 区间和性能示例。

正文从一次参数调整引出工程问题，先分辨 kernel、engine 和在线接口的测量边界，再用用户侧结果与内部状态对照。特别说明 TTFT、TPOT、ITL、E2E 和 throughput 的计时/统计边界可能因工具不同而变化；将负载 spec、客户端自身排队、warm/cold cache、请求 trace、step trace、失败请求和参数复现纳入一条实验闭环。

保留原大纲所有 53.0–53.20 与子章节锚点。代码只用于展示最小指标收集器和请求到达时间样例；将未测量内容标清，不编造本地性能数字或通用调参收益。研究来源包括 vLLM v0.34.0 benchmark/sweep 官方文档、SGLang 主分支在线 benchmark 文档、NVIDIA GenAI-Perf 指标文档和 MLPerf 官方场景规则。

## 研究与证据

- 来源版本、支持范围和未验证事项：[研究记录](../../research/book-24-llm-inference-engine/book24-serving-benchmark-evidence-2026-12-09.md)。
- 本轮发现：不同工具的 TPOT/ITL 采样单位可以不同；SGLang 将 raw throughput 和按 SLO 过滤的 request goodput 分开；vLLM 提示重复运行可能复用 prefix cache，参数 sweep 支持 warmup 和重复试跑；MLPerf 场景示例说明固定并发与 Poisson 到达针对不同问题。
- 没有运行服务器、压测客户端、GPU 或参数扫描；没有验证任何延迟、吞吐、goodput、SLO、置信度或调参收益。

## 修改与校验

- 直接替换 book-24-llm-inference-engine/chapters/53-构建serving-engine的benchmark指标和调参实验框架.md。
- 正文与已确认章节大纲的 53.0–53.20 及子标题锚点逐项一致（40/40）；研究记录本地链接存在；tilde 代码围栏成对；无行尾空格；git diff --check 通过。
- 未运行自动化测试、benchmark 或 PDF 构建。示例代码仅说明记录数据的教学方法，不表示已在项目环境执行验证。
- 没有改动本册目录、章节大纲或其他配套资料。

## 后续

继续按章节顺序检查并精修第五十四章及后续内容；本记录只确认第五十三章正文修改，不代表本册或后续书册完成。
