# 第二十四册第 6 章精修记录（2026-12-08）

## 范围与决定

- 直接重写 book-24-llm-inference-engine/chapters/06-推理框架推理平台和ai-infra的边界.md 全章；保留有效章节大纲规定的 6.0–6.17 标题、顺序和中心思想，采用中心不变重写。
- 不使用既有 progress 判断本章是否可跳过；本轮依据旧正文、有效章节大纲、书册总纲和本轮研究完成修改。
- 原稿按三层分别列职责和指标，但没有讲清产品本身会跨层、engine scheduler 与 Kubernetes scheduler 的对象差异，也缺少能把客户端延迟映射到各层证据的贯穿请求路径。

## 正文组织

- 延续上一章代码助手场景，用一次代码审查请求解释请求、资源、控制和指标的交接。
- 用 Mermaid 图和责任表呈现三层；明确该划分按决策对象理解，不是固定产品分类。
- 用 vLLM V1、KServe 0.21、Kubernetes 和 Triton 的具体实现说明产品边界会交叉，并区分 Pod/Node 放置与模型请求/token 调度。
- 将平台与 engine 的交接拆成请求、观测、控制和健康状态四类接口。
- 用 TTFT p99 变差和成本过高两个案例组织分层排查与优化，补充验证点、面试回答、常见误区和练习。

## 研究依据与边界

- 新证据已追加到 research/book-24-llm-inference-engine/book24-serving-engine-overview-evidence-2026-12-01.md 的 2026-12-08 补充章节。
- 核对了 vLLM latest 架构文档中的 API server、engine core、GPU workers 和 scheduler 职责；Kubernetes scheduler 的 Pod/Node 放置职责；KServe 0.21 的 control/data plane；Triton scheduler 的请求分派与 batching 能力。
- 这些来源支持实现实例，不构成跨公司的统一架构标准。产品可能跨层，组织责任和接口需按实际部署定义。
- 未部署或运行 vLLM、KServe、Triton、Kubernetes；没有做扩缩容、节点调度、服务延迟或成本实验。

## 验收状态

- 已保留本章有效大纲要求的全部标题和中心思想；没有改动目录或章节结构。
- Mermaid 源码、正文引用、空白和大纲标题已作静态核对；GitHub 页面尚未实际渲染，因为本地修改未发布到目标页面。
- 未运行测试或 PDF 构建；本章没有新增可执行代码。
- 第五章公式的 GitHub 页面渲染也仍待发布后逐式确认，已在 chapter-05 交接记录中注明。

## 后续交接

- 下一章为第二十四册第 7 章“实现最小 tokenizer、model wrapper 和 generate loop”。
