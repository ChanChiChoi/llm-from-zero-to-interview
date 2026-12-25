# 第十五册第八章视频生成与 World Model 实战讲解证据

核验日期：2026-12-02。

本记录只保存本轮核验的来源事实、方法含义和适用边界。章节教学案例中的机器人、杯子、尺寸和轨迹均为说明机制的构造示例，不是模型实验结果。

## 本轮核验

| 来源 | 核验事实 | 教学可用点 | 证据边界 |
| --- | --- | --- | --- |
| [WBench v1](https://arxiv.org/abs/2605.25874) | 论文把交互视频评估拆成视频质量、场景遵循、交互遵循、一致性和物理符合度五维；包含 289 个案例、1,058 轮交互、四种交互类型，并称其 22 个自动子指标经过人工判断校验。 | 可用来说明“生成一段看起来连贯的视频”与“多轮按动作改变场景”是不同验收问题；评估需要逐轮留存条件和结果。 | 这是特定预印本、测试集、接口、模型和评分器的结果；人工校验不意味着单条视频的所有自动评分都可靠，也不证明真实环境安全。 |
| [PVBench v1](https://arxiv.org/abs/2610.26711) | 论文提出 600 个提示、七个领域、46 个维度；用对象级姿态、度量尺度、表面法线、运动量和守恒残差等测量物理合理性，并报告自动指标与人工判断的校验。 | 可用来说明物理一致性应落到可观测对象和量上；先确认画面是否足以测量，再解释物理分数。 | 结果绑定该论文的提示、模型、视觉抽取器和校准协议。检测、跟踪、分割和尺度估计的误差会进入量测；不可观测关系应标成未知。 |
| [V-JEPA 2 官方研究页](https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/) | 公开摘要描述：先在大规模图像/视频上预训练，再用少于 62 小时的 DROID 机器人视频训练 action-conditioned latent world model；论文报告在两处实验室使用图像目标规划 Franka 机械臂完成抓取和放置。 | 可用来区分纯视频预测与动作条件规划：规划路线把候选动作、预测结果、目标距离和重新规划连成闭环。 | 这是作者报告的特定机器人、数据、实验室和短时任务；不能外推到通用机器人、长期自主任务或安全保证。 |

## 复用的章节事实来源

本章已有并保留的扩散、视频表示和 benchmark 来源由 [多模态、扩散与视频论文证据](../book-10-paper-reproduction-research/multimodal-diffusion-video-evidence-2026-12-01.md)、[视频生成评估证据](../跨册专题/评测与安全/video-generation-evaluation-2026.md) 和 [视频生成与交互式世界建模来源](../跨册专题/综合研究/video-generation-world-modeling-and-sora-lifecycle-2026.md) 支持。上述记录分别核对了 Video Diffusion Models、Make-A-Video、Imagen Video、Lumiere、CogVideoX、Sora 2024 研究说明、FVD、VBench-2.0、PVBench、KeyFrame-Compass、WBench、World Models' Last Exam in Physics 与 World-in-Context 的公开方法和边界。

本轮网页检索用词包括 `2026 video generation world model interactive benchmark WBench`、`PVBench physical consistency benchmark`、`2026 video generation temporal consistency physical reasoning` 和 `V-JEPA 2 official world model robot planning`。网页摘要用于定位和交叉核对；具体数字和方法描述按链接到的论文/官方研究页面引用，未将新闻或演示视频当成模型规格证据。

## 使用范围

这些来源支持把章节解释组织为三道递进验收：视频是否满足视觉和时间条件；动作干预是否改变了预测结果；预测是否在 rollout、规划和真实环境中经受验证。它们不证明“视频看起来逼真”即可称为 world model，也不证明任何 benchmark 分数等同于产品验收。
