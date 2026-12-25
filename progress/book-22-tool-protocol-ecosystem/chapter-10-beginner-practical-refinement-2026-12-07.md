# 第二十二册第十章精修记录：能力发现与模型可见工具集

日期：2026-12-07

范围：按现行 02a 大纲保留 10.1–10.5 中心和层级，对原章节作主题思想不变重写式精修。重新核对当前章节正文和章节设计；没有依据历史 progress 记录跳过内容。

## 诊断与讲解路径

章节对目录、候选项、请求定义和执行端点的区分，以及 MCP/OpenAI/Anthropic 的实现边界已经明确。主要理解断点在 10.3：ToolScope、ToolMenuBench 与课程讲义的研究介绍占了较多篇幅，读者还不容易从一个实际问题判断“筛选是否漏掉正确工具、模型是否选错、调用是否真正完成”。

依据 02 的锚点要求，组合一个贯穿客服查物流场景、边界任务表、候选到业务结果的分阶段评测示例和故障定位过程。数字明确标作教学假设，不冒充实测结果。10.2 更新 OpenAI Tool Search 核验日期，并把 hosted/client-executed 的差异改写成“API 搜索/应用搜索”的直接解释；保留 Anthropic 与 MCP 字段均属各自产品/协议的边界。

## 研究依据

本轮联网核对 OpenAI Tool Search、Anthropic Tool Search、MCP 2026-07-28 Tools 规范和 OpenAI Evaluation best practices。新证据及支持边界见 `research/book-22-tool-protocol-ecosystem/capability-discovery-visible-tool-set-2026-12-07.md`。

## 修改内容

- 10.2 更新 Responses `tool_search` 模型支持范围的核对日期，说明 hosted 搜索由 API 完成、client-executed 搜索由应用完成，并联系租户/项目状态的实际选型因素。
- 10.3 将学术基准综述改为客服查物流的工程评测：覆盖同义问法、信息不足、跨租户和陈旧 schema；比较候选召回、工具选择、业务结果、上下文 token 与发现延迟；补充分阶段故障定位。
- 所有评测样本和数字明确标为教学示例；说明授权暴露不能由成本或任务成功分数抵消。

## 验收

验收通过：正文标题层级与 02a 的 10.1–10.5 一致；检查本章及新增记录中的 Markdown 链接语法与代码围栏；官方链接均已核对；`git diff --check` 无输出。未构建 PDF，未运行自动化测试；本轮未修改公式或代码。
