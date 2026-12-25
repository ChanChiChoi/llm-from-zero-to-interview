# 第十五册第三、四章实战化精修交接

日期：2026-12-02

## 本轮范围

本轮直接修改原章节文件，没有另建精修稿目录。章节中心和目录顺序保持不变，改动目标是让零基础读者先沿具体请求看清数据路径和工程责任，再读 shape、公式和架构术语。旧 `progress/` 记录没有用于判断章节是否跳过。

## 第三章：Vision Encoder

正文：[03-vision-encoder.md](../../book-15-multimodal-generative-models/chapters/03-vision-encoder.md)

- 以合同页的区域证据为贯穿线，连接像素预处理、CNN/ViT patch、位置、全局与局部表示、压缩、分辨率和下游评估。
- 把“全局检索好不等于小字 OCR 或区域定位好”作为贯穿判断，用原图裁剪、位置映射和任务分母解释工程边界。
- 复杂机制先给图片/patch 过程和可复算尺寸，再给卷积、attention 或位置公式；模型实现与论文结论保持版本边界。
- 新增证据映射见 [第三章研究记录](../../research/book-15-multimodal-generative-models/book15-vision-encoder-practical-evidence-2026-12-02.md)。

## 第四章：VLM 架构

正文：[04-vlm架构.md](../../book-15-multimodal-generative-models/chapters/04-vlm架构.md)

- 以同一份三页合同问答对照 prefix projector、cross-attention、Q-Former 和 Perceiver resampler，解释信息如何到达语言模型、每条路线保留什么以及哪里可能丢失。
- 把 shape、query 读取、页面 mask、上下文长度、缓存、label mask、训练阶段和反事实排查接在具体工程动作之后；玩具权重和成本数字明确不是实测。
- 调整 prefix 因果上下文的公式与说明，写为从位置 1 到位置 t 的上下文，强调可见范围由因果 mask 决定。
- 新增证据映射见 [第四章研究记录](../../research/book-15-multimodal-generative-models/book15-vlm-architecture-practical-evidence-2026-12-02.md)。

## 验收状态与边界

- 第三、四章 Markdown 围栏数量为偶数；未发现行内 `$` 分隔不成对或缺失的相对 Markdown 目标。
- `git diff --check` 对这两章通过。
- PDF `--dry-run` 未完成：环境缺少 `pandoc`，脚本在检查构建命令前退出。未声称 PDF 构建或公式实际渲染通过。
- 第四章现有 Python demo 未改代码、未重跑；正文里保留的旧验证标记不表示本轮重新验证。

## 后续

继续精修第五章“多模态 Instruction Tuning”，重点从一条合同问答样本出发，检查样本对象、模板编译、助手 label 范围、不同任务数据、质量与混合、batch、反事实评估和单位成功任务成本。读完正文与有效章节契约，再决定是在原章节中心下重组讲解还是仅重写局部。
