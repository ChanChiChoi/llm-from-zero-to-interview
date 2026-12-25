# 第 63 章精修记录

## 本次处理

- 直接替换 `book-24-llm-inference-engine/chapters/63-nextn多token候选路线.md`，保留大纲中的 63.0–63.12 全部 13 个正文锚点。
- 面向第一次接触 serving 的读者，按“读配置、确认实际 worker、检查候选生命周期、验证状态回滚、评估负载、设置降级”的顺序展开；用 DeepInfer/SGLang 配置对照、工具调用被拒绝的轨迹、候选资源表和部署 manifest 组合讲解。
- 明确区分模型自带 MTP、实现专用环境变量和 runtime 算法别名；把跨实现候选字段清单标成设计检查单，不误写成统一 API。
- 新增 `research/book-24-llm-inference-engine/book24-nextn-serving-contract-evidence-2026-12-09.md`，依据 DeepInfer 和 SGLang 当前官方仓库/文档记录 NEXTN 语义及版本边界。

## 静态核对

- 正文标题锚点与第 63 章大纲逐项核对。
- 检查代码围栏、研究记录相对链接、技术来源链接及空白格式。
- 未运行测试、PDF 构建、模型服务或 benchmark。

## 后续

- 按现有章节顺序继续精修第 64 章，并继续保持小白可读、工程实战和资深项目工程师面试准备这三个要求。
