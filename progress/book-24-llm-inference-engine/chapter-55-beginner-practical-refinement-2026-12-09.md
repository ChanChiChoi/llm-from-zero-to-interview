# 第五十五章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：继续落实从第六册开始向后精修的目标：让小白读者理解多 worker serving 的实际请求路径，能与资深项目工程师面试官讨论 worker 选择、容量、缓存局部性、故障和重试取舍；使用平铺直叙、实战讲解。
- 范围：仅直接替换第二十四册第五十五章正文并保留章节锚点；不使用旧 progress 状态决定本轮任务范围。

## 诊断与写作决定

旧稿覆盖多 worker、round-robin、负载评分、cache locality、TP/PP/EP、健康检查、重试、状态边界和 benchmark，但用未验证的加权 score 常数和最大输出估算 KV 块，容易被误读为可直接复制的生产路由算法。它也把没有输出时的 retry 写得过于绝对，并容易让读者混淆 GPU worker、模型副本和 router 可路由 worker。

正文从“多加 GPU”有两种不同效果开始：独立副本按请求扩展，以及单个模型副本由多 GPU 协作。将路由过程拆成能力过滤、健康检查、负载/cache 比较、worker admission；说明负载快照可能滞后、KV block 容量是 worker 本地、sticky owner 需要 fallback。重试部分加入 attempt ID、旧任务隔离和 response bytes/已 streaming 的边界，并说明 temperature=0 不足以保证跨 worker 透明重放。

保留 55.0–55.25 与其子标题全部锚点。示例默认值和打分权重没有写成通用策略；research note 对 SGLang 与 NVIDIA Dynamo 的当前策略均标明来源版本和适用边界。

## 研究与证据

- 本轮来源版本、支持范围和未验证事项：[研究记录](../../research/book-24-llm-inference-engine/book24-multiworker-router-evidence-2026-12-09.md)。
- 复核 vLLM 并行与 DP load balancing 文档、SGLang sgl-router policies/admission/retry 说明、NVIDIA Dynamo cache-aware routing 文档。
- 未部署多 GPU/多 worker；未比较 round-robin、power-of-two、cache-aware 或 sticky 策略；未验证负载快照滞后、失败恢复、实际 retry、安全性或任何吞吐与延迟收益。

## 修改与校验

- 直接替换 book-24-llm-inference-engine/chapters/55-多worker多gpu和request-router从单机engine到分布式serving.md。
- 正文与已确认大纲的 55.0–55.25 及子标题锚点一致（38/38）；研究记录本地链接存在；tilde 代码围栏成对；无行尾空格；git diff --check 通过。
- 未运行自动化测试、benchmark 或 PDF 构建；正文路由步骤是教学分析框架，不代表任何框架的源码打分实现。
- 没有改动本册目录、大纲或其他章节。

## 后续

继续按章节顺序精修第五十六章及之后内容；本记录只确认第五十五章正文修改，不代表本册或后续书册完成。
