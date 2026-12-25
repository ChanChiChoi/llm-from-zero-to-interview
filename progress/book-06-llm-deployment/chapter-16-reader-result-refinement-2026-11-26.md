# 第六册第 16 章读者结果精修交接（2026-11-26）

## 核心目标

持续按本次书籍精修方向处理：面向小白读者，以直白的场景和操作过程先讲清机制；读者学完后能在企业项目工程师面试中说明实现、排错证据、适用边界、质量风险和成本取舍。旧 progress 记录不作为免改依据；直接修改原章节。

## 本章改动

- 直接修改 `book-06-llm-deployment/chapters/16-fp8-kv-cache.md`，保留原有 52 个标题和中心思想。
- 将 KV 容量计算改为从一个请求、每 token 字节和 128K/1M 长度账本开始，再给通用公式；增加 scale 与 metadata 的简化字节示例。
- 把 FP8 的 500→448 编码过程放到通用量化表达前，明确 payload 需配套 scale 和具体 dtype variant。
- 把 K 误差如何移动 attention 权重、V 误差如何影响聚合内容改成两位置数值追踪，再说明公式和 K-only/V-only 诊断。
- 单成功任务成本先以 BF16/FP8 两个假设成本和成功率对照，再呈现期望成本近似。
- 更新 vLLM 当前 per-head 校准与跳层接口边界、Transformer Engine 2.21.0 FP8 scaling 文档、SGLang 当前 NVFP4 硬件和功能限制；显式记录 SGLang 页面 E4M3 最大值与 OCP OFP8 的数值差异，避免仅凭格式名推断运行时类型。
- 增加 AscMLA 预印本及其报告结果的来源边界，并在本章小结附上面试回答框架。
- 在 `research/book-06-llm-deployment/book06-serving-deployment-evidence-2026-11-18.md` 增加第 22 节，记录动态 runtime 文档与 AscMLA 证据、版本和适用限制。
- 教学 Python 示例只做静态审阅，未运行；代码状态日期更新至 2026-11-26。

## 静态检查

- `git diff --check -- book-06-llm-deployment/chapters/16-fp8-kv-cache.md research/book-06-llm-deployment/book06-serving-deployment-evidence-2026-11-18.md`：通过。
- 与原文件比较，52 个标题均保留。
- `~~~` 围栏 36 行，成 18 对；行内数学定界符数量为偶数。
- 本地 Markdown 链接 56 个，未发现缺失目标。
- Python 教学示例、公式排版和 PDF 渲染未执行/未检查；FP4 的生产收益仍须由目标硬件、锁定版本和业务验收集验证。

## 后续

继续完整阅读并精修第六册第 17 章及之后章节，再按书册顺序推进第七册和后续书册；不以旧进度条目判断章节无需修改。
