# 第十五册第六章精修交接

日期：2026-12-02

## 本章目标

保留目录中“Diffusion 基础”的中心与标题结构：解释加噪、训练目标和反向采样，使读者能复算 DDPM 路径，并说明参数化与 sampler 的关系。正文按本轮核心目标调整讲解方式：先让初学者看见数据如何经过训练和生成，再引入公式；面向工程讨论时能说明配置兼容、误差传播、成本和失败边界。

## 本轮修改

- 用 `x_0=2`、`bar_alpha_t=0.81`、`epsilon=0.5` 的单坐标轨迹贯穿加噪、噪声预测、`x_0`/`v` 换算和反向采样，并明确它只解释一个坐标，不代表像素互相独立。
- 在离散加噪、累计噪声、SNR、参数化、反向分布、CFG、latent 成本和 Flow Matching 等公式前补充直白解释或可复算例子；保留必要数学表达及定义域条件。
- 说明训练时已知干净样本与构造噪声，生成时只有当前状态和模型估计；明确 scheduler 配置不能仅凭 `from_config` 认定与 checkpoint 兼容。
- 更新 Diffusers 文档引用到 v0.42.1，同时保留经典 Stable Diffusion pipeline 的 v0.35.1 固定源码快照用于解释特定实现。
- 标题和章节中心未改，未执行章节中的 Python demo。

## 研究与验收

- 本章研究证据见 [`research/book-15-multimodal-generative-models/book15-diffusion-practical-evidence-2026-12-02.md`](../../research/book-15-multimodal-generative-models/book15-diffusion-practical-evidence-2026-12-02.md)。论文与官方文档的结论均注明适用边界。
- `git diff --check` 通过。
- 静态检查确认 78 个标题与基线一致；120 个围栏标记成对，含 49 个数学块；本章没有本地 Markdown 链接。
- 本轮未运行 demo 或测试。PDF dry-run 因环境缺少 `pandoc` 未能验证渲染；数学源码检查不等于 PDF 公式渲染验收。

## 继续顺序

下一步按第十五册目录顺序精修第七章及之后章节，不因旧进度记录而跳过。后续仍以当前模块 02 的教学锚点、各章有效目录契约和本轮研究为依据。
