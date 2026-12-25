# 第23册第30章交接：模型路由

日期：2026-12-02

## 完成内容

- 重写模型/版本选择、endpoint 负载均衡、能力过滤、质量/成本路由和区域约束。
- 区分 Retry、Fallback 与 Degradation，补充错误分类、总 deadline/预算、流式开始后的重试风险及过载保护。
- 补充灰度稳定性、版本化路由配置、route trace 和 GenAI 遥测隐私边界。
- 删除虚构的模型质量/价格/时延数据、通用线性打分和成本/延迟估算公式，以及大型 Python 路由器和虚构输出。
- 新建本章章节契约和研究记录；未修改目录标题、plan.md、PDF 或其他册。

## 依据

详见 [本章研究记录](../../research/book-23-ai-infra/book23-model-routing-2026-12-02.md)，来源包括 OpenAI 模型选择/延迟指南、FrugalGPT 论文、LiteLLM Router 文档、Google SRE 与 OpenTelemetry。

## 验收

- 章节、契约、研究记录和本交接的静态 Markdown、链接、围栏检查通过。
- 定向 git diff --check 通过。
- 未运行测试、示例或 PDF 构建。
