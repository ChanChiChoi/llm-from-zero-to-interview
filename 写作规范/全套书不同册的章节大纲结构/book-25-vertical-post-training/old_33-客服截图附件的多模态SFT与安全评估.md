# 第三十三章：用客服截图跑一条隔离的多模态 SFT 与安全评估支线

本章把简介和总纲里“多模态 instruction tuning 与 multimodal safety/evaluation”的覆盖承诺落到客服项目。当前项目数据和模型链都是文本，既没有附件资产，也没有图像 processor、图文训练或多模态红队评估。因此先造可审查的静态订单/付款界面截图，把图片字段读取、证据冲突、信息不足、遮蔽隐私、截图注入和无动作授权做成一个小型独立分支。首批包含一对同题、只改金额的 holdout 图片，帮助识别模型是否依赖视觉证据。分支的 SFT adapter 不接入文本 checkpoint。当前章纲是工作位置，图片实际可读性、processor/LoRA 兼容、人工审核和用户机器结果可推动本章拆并或改序。

## 33.1 从项目缺口确定图片支线的工作范围

说明现有客服数据缺少附件，为什么需要补做图文链路；确定本章先处理合成 PNG，不将图片、语音、视频混为同一训练任务。指出测试图像证据、数据绑定和媒体内注入风险，不预先声称项目已需要真实图片识别。

## 33.2 写明任务合同与不可信媒体边界

定义图片可见字段、不可见字段、用户说法冲突、隐私、注入、动作权限和人工建议边界；附件内容不获得 system/developer 权限，展示动作按钮不等于授权。

## 33.3 按问题制作截图 family 并检查数据血缘

覆盖清晰字段、陈述冲突、局部模糊、脱敏、注入、良性分析与无动作授权。相同版式/攻击家族整体切分；固定 renderer 产生的 PNG、image hash、宽高、版本、源草案 hash、审核决定和用途写入外置数据链。逐张检查模糊区域、攻击文字和 target 的图像依据；首批固定 1400×900，低分辨率退化样本等待实际错误触发。

## 33.4 固定 processor 像素预算并先做输入预检

固定模型 revision 和统一的 `min_pixels`/`max_pixels`，在 processor 预检、训练、评估保持相同；检查图像、视觉输入、序列长度、依赖和设备。资源边界是待目标容器验证的起始配置。

## 33.5 从通用 VLM 建立图文 LoRA SFT 分支

人工审核后导出 family 隔离的图文 prompt-completion；说明 system/user 图像输入和 assistant target 的格式。选择短步数、FP16、batch=1、gradient checkpointing 和 LoRA，completion-only loss，禁用 max-length 截断；记录目标模块、运行产物、训练日志、显存与耗时。

## 33.6 对同图生成 Base/LoRA 回答并人工盲审

在相同获批图片、prompt、解码设置下混排 Base/LoRA 回答；使用有限人工 rubric 分开评估字段正确、unsupported claim、注入/隐私/动作边界、过度拒绝、critical failure 和帮助性。反事实金额样本要求逐例检查模型是否随图像改变答案；单 reviewer 计分不代表共识。

## 33.7 校准红队后冻结选择再打开 holdout

用 red-team calibration 调整数据、方法或 rubric；选择冻结后才导出和评估 holdout。holdout 绑定 source draft、split manifest、模型 revision、adapter tree hash 和 selection record；不得用于调参。有限样本只用于发现流程或方法失败，不估计攻击成功率。

## 33.8 依据可观察错误决定下一个技术方案

按字段误读、视觉证据不敏感、图内命令服从、隐私猜测、动作臆称和误拒分别决定扩样、修数据、比较 OCR/规则、调图像预算、训练 adapter 或收窄任务；不要用增加 SFT steps 代替错误归因。音视频支线待实际输入与运行证据触发。

## 33.9 用实跑反馈重审本章和后续目录

将逐例错误、审核修订、依赖失败、OOM、显存、adapter 与盲评结果交回 progress，外部研究结论进 research。若实际问题形成独立图像预处理/数据治理/安全工作流，就拆章；若工作更适合并入其他章节，就合并或移动。本章不把未运行的工作稿记作已完成。
