# 第七册第十四章：前沿模型发布证据的实战审计

**日期：** 2026-11-30
**正文：** `book-07-evaluation-experiments/chapters/14-frontier模型证据等级.md`

## 本轮复核与教学判断

- 重新完整阅读当前 1,190 行章节，并对照第七册简介、目录职责、旧审计记录和当前研究来源。书册设计目录中没有找到第七册的独立 02a 文件，因此用本册简介/目录作为章节契约；旧记录只作来源和变更交接，不用作跳过依据。
- 按正文规范 02 的知识锚点复核讲解：从“官方说更强/支持 1M”这类熟悉发布句开始，逐步拆最小 claim，再沿来源、协议、测量、不确定性和适用范围走到可辩护的结论；公式前已有手算例子，后面有来源表、核对步骤、NoPE 逐层诊断和静态 Claim Ledger Demo。当前教学顺序已平铺直叙，多个形式互补，故保留章骨架，不做表面上大幅改写。
- 读者能练习的是企业项目中的具体审计动作：确认 model ID/revision、核对任务和 scorer、记录工具/预算/effort/safeguards/fallback、辨认发布方表格与独立测量、写出边界和下一项复测。原 Grok/Opus/Fable 案例已有面试追问与下一步复测，符合本次实战目标。
- 本轮需要更新的是动态版本事实：Fable 5.2 已发布，若仍只展示 5.1 的历史数字，读者容易误把旧版本作为当前评测对象。

## 正文与资料修改

- §14.22 更新案例时间说明：官方 xAI/Anthropic 发布页复核到 2026-11-30，动态第三方页面仍保留其正文标注的具体查阅日。
- 将 §14.22.3 改为 Fable 5.1→5.2 版本审计：加入 Anthropic 发布表报告的 OSWorld 2.1 offline-set partial `89.3%/83.5%`，说明表格按各模型最高可用 effort（除非另注）且默认开启 safeguards；与 5.1 System Card 中 OSWorld 2.0 partial/strict `77.9%/41.7%` 分开，不计算跨 revision 的版本提升率。明确新值仍是发布方结果，不是独立复现。
- 在 `research/book-07-evaluation-experiments/book07-frontier-model-claim-evidence-2026-11-26.md` 保存 2026-11-30 官方发布页复核范围、事实和边界；在 `PAPERS.md` 单列 Fable 5.2 入口并回链研究记录。
- 一手来源：[Anthropic Fable/Mythos 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)（2026-11-09）；页面方法脚注指向其 [System Card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)。发布页支持其报告表格和说明；未从 PDF 读取器提取新方法细节。xAI Grok 4.7 发布页与 API 页面于 2026-11-30 复核；Opus 5.5 发布页仍标 2026-09-22。没有刷新 DataCurve/Artificial Analysis 动态数据，正文仍把其读数限制在 2026-11-26/27 页面快照。

## 静态验收与边界

- 正文 1,199 行，Markdown 围栏 18 个标记、9 对闭合；所有本地 Markdown 链接目标存在。
- `git diff --check` 对本轮目标正文、`PAPERS.md` 和研究记录通过。示例代码未运行；未运行测试、模型、benchmark 或 PDF 构建。
- 本轮公式没有改动；源码围栏与链接已静态检查，没有可用的 PDF/目标渲染器视觉预览，不能声称公式排版门禁通过。

## 后续

- 继续第七册第十五章，重新完整阅读正文并根据 02 锚点检查任务簇、系统配置、验证证据和失败归因；不依照旧审计完成状态跳过。第八至第二十四册仍属于本次连续精修目标。
