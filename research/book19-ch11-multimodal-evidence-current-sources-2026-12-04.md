# 第十九册第十一章：多模态证据链与接口事实

研究日期：2026-12-04

本记录保存正文修订所需的事实、实现细节和证据边界，不记录书稿编辑流水。

## 图像预处理与坐标

- OpenAI 当前 Images and vision 文档说明 `detail` 可使用 `low`、`high`、`original`、`auto`，省略时默认 `auto`；支持值与尺寸、patch 处理依模型而异。`original` 不等于所有模型都保留任意原始尺寸，部分限制会触发缩放，另一些 patch 上限会拒绝请求。坐标相关任务应按实际模型限制和最终预处理复核，并把结果坐标映回原图。来源：[Images and vision](https://developers.openai.com/api/docs/guides/images-vision)。证据类型：当前官方接口文档；不支持对特定任务准确率的主张。
- Google Document AI Enterprise Document OCR 文档说明该产品可返回页级图像质量信号，包括模糊、小字、内容截断和眩光等；数字文档可能误报，质量结果适合作为分流提示，不等于字段正确或业务真值。文档还说明 OCR 处理器版本变化可能改变行为，因此记录并固定版本有助于回放。来源：[Enterprise Document OCR](https://docs.cloud.google.com/document-ai/docs/enterprise-document-ocr)。证据类型：供应商当前产品文档；只证明该产品能力与限制，不可外推到所有 OCR 实现。

## 语音转写工作流

- OpenAI 当前 Transcription 指南区分已录制文件和实时音频流：文件转写推荐 `gpt-transcribe`，麦克风、通话或仍在到达的媒体流使用 `gpt-live-transcribe`。对已录制文件启用流式响应不会变成实时会话。当前指南还提醒领域关键词是提示，应评估是否使模型输出原音频中没有说出的词。来源：[Transcription](https://developers.openai.com/api/docs/guides/transcription)。证据类型：当前官方接口指导；具体参数与事件仍需按调用版本核对。
- 截至研究日期，官方弃用页面将 `whisper-1`、`gpt-4o-transcribe`、`gpt-4o-mini-transcribe`、`gpt-4o-transcribe-diarize` 和旧 `/v1/audio/translations` 端点列为弃用，并列出 2027-02-26 关闭日期及推荐迁移路径。迁移不能只改模型 ID，还应核对输出格式、说话人/时间戳等依赖。来源：[API deprecations](https://developers.openai.com/api/docs/deprecations)。证据类型：截至研究日期的 API 生命周期信息，具有时效性。

## 多模态输入安全

- OWASP File Upload Cheat Sheet 说明上传方提供的 MIME 类型容易伪造，文件签名校验也不应单独作为安全控制。来源：[File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)。证据类型：通用安全工程指导，不证明目标上传链路已落实控制。
- OWASP LLM01:2025 描述来自网站、文件和多模态输入的间接提示注入风险，指出不存在可保证万无一失的单一防护；最小权限、输入/输出处理与高风险动作控制用于降低影响。来源：[Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)。证据类型：风险分类和缓解指导，不是目标系统的攻击率测试。

## 论文与数据集主张

- DocVQA v3（2021-01-05）报告 50,000 个问题、12,000 多张文档图像及 94.36% 的人类准确率；论文指出依赖文档结构理解的问题仍有明显差距。来源：[DocVQA](https://arxiv.org/abs/2007.00398)。结果限于该数据集和任务定义。
- ChartQA 报告 9.6K 个人工问题和 23.1K 个由图表摘要生成的问题，强调图表视觉与逻辑/算术推理。来源：[ChartQA](https://arxiv.org/abs/2203.10244)。benchmark 不等于任一企业图表任务的上线质量。
- POPE 采用轮询式对象存在性提问研究大型视觉语言模型描述中的对象幻觉。来源：[Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355)。它不覆盖所有文档、视频或字段任务。
- Grounding DINO v5（2024-07-19）描述可由类别名称或 referring expression 指定对象的开放集检测器。来源：[Grounding DINO](https://arxiv.org/abs/2303.05499)。候选框不是业务真值，需在目标场景验证。
- Video-MME v3（2025-05-30）报告 900 个视频、254 小时、2,700 个问题，视频时长从 11 秒到 1 小时，并包含字幕和音频。来源：[Video-MME](https://arxiv.org/abs/2405.21075)。测试集分布不替代监控、会议或工业现场评估。
- Whisper 论文报告在约 680,000 小时多语言、多任务弱监督上训练并评价其基准泛化。来源：[Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)。训练规模和论文评测不能保证任意业务中的金额、姓名等关键字段正确。

章节里的票据、音频、视频、指标和账本数值均为合成教学例子，用来练习追溯输入、分母、第一处分歧和业务状态；它们不是以上论文或产品的实测结果。
