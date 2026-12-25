# 第十五册第十三章正文精修记录

日期：2026-12-03

## 本轮契约与诊断

本章契约聚焦 encoder-free、unified、native 与 end-to-end 的边界，并让读者沿 token 化、位置、mask、训练目标和处理器判断统一路线的真实边界。精修保留原有术语辨析和数据路径范围，不把“统一”简化成单一架构标签。

旧稿机制覆盖较全，但多个小节先列符号再解释作用；位置、mask、压缩、loss 和评估缺少一个可反复追踪的同一任务，导致小白需要在抽象表示之间自行建立联系。本轮以一张合成财务表格截图为全章主锚点，贯穿“第三条合计比第二条多多少、差额来自哪一项”，把视觉 patch、OCR、坐标、token 序列、mask、信息压缩和错误归因放在同一数据路径里。公式保留为归纳工具，先讲输入、变化和可观察结果；合成金额、patch 数、loss 和注意力算例均明确为教学假设。

## 研究状态

已核对 Chameleon、Unified-IO 2、Emu3、Show-o、Transfusion、ImageBind、Qwen3.5-Omni、Qwen3-VL、Multimodal Bottleneck Transformer、Transformers 5.22.1 多模态模板及 OWASP GenAI LLM Top 10 2026。研究支持范围、版本及外推边界见 [`research/book-15-multimodal-generative-models/book15-ch13-encoder-free-unified-multimodal-evidence-2026-12-03.md`](../../research/book-15-multimodal-generative-models/book15-ch13-encoder-free-unified-multimodal-evidence-2026-12-03.md)。

## 正文调整与验收

- 用财务表格截图说明模块化与统一路径，并先区分 patchifier、tokenizer、encoder、共享主干和输出 decoder 的责任。
- 将表示层、序列布局、二维/时空位置、mask、连续/离散/混合 token 化、任务失真和多模态 loss 放回同一任务，补上来源追踪、无效配置、反事实对照和失败定位。
- 增加处理器 manifest、公开论文可支持/不能推出的结论、任务级评估、安全信任边界及部署回放的工程决策；保留 13.0—13.17 标题层级与原 Python 清单示例。
- 章节内 patch 数、金额、评估比例、loss 和 attention 权重都是教学构造；真实架构和接口结论按指定论文版本、Transformers 文档版本或官方风险条目限定。
- 原有 10 组 fenced code block 与基线逐字一致，未执行 Python 示例。静态检查确认标题层级一致、代码围栏闭合、行内 `$` 配对、相对链接有效；`git diff --check` 通过。手工复核表格差额、token 算术、评估分母及平方代理。
- 本轮未构建 PDF；公式的最终目标渲染仍待第十五册相关章节完成后统一构建和目视检查。

## 后续

继续按第十四章契约精修完整请求的媒体预算、时间覆盖、processor、缓存和质量成本；第十三章完成不代表第十五册或第六册起的持续精修目标完成。
