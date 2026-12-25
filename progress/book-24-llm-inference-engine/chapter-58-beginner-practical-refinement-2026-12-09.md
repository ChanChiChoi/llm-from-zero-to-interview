# 第五十八章面向初学者的实战精修记录

- 日期：2026-12-09
- 目标：继续落实从第六册开始向后精修的核心目标：面向小白读者，采用平铺直叙、偏工程实战的讲解，让读者能和资深项目工程师面试官讨论模型部署、探针、容量、发布和回滚。
- 范围：直接替换第二十四册第五十八章正文并保留章节锚点；不使用旧 progress 记录决定当前任务范围。

## 诊断与写作决定

旧稿覆盖镜像、CUDA 版本、模型权重、探针、drain、滚动升级、canary、OOM 和 NCCL hang，但用“一启动就 ready”的线性清单说明部署，容易把 Kubernetes 的 Pod 更新参数误读为 GPU 容量策略，也把 readiness、liveness 和 worker/router 注册责任混在一起。示例给出看似可直接复制的资源参数，没有充分说明其模型、GPU 和负载边界。

新稿以模型 revision A 升级到 B 的具体发布场景开篇，按镜像/模型制品/运行配置三个版本层、分阶段启动、健康状态、router 注册、drain、发布放量和回滚的顺序讲解。组合版本表、状态表、启动/下线流程、故障分层、Canary/Blue-Green 对照和发布演练等正文锚点教学形式。明确说明 Kubernetes probe 和 Deployment 更新行为只提供平台机制，GPU group 可用性、模型 readiness、请求 drain 和模型级流量切换仍需 serving 层设计；不提供通用 CUDA 版本矩阵、GPU surge 数值、KV 容量或质量/延迟阈值。

## 研究与证据

- 本轮来源版本、可支持结论和未验证边界：[研究记录](../../research/book-24-llm-inference-engine/book24-production-deployment-evidence-2026-12-09.md)。
- 复核 Kubernetes probes、Deployment rolling update、Pod termination 与 workload management 文档；NVIDIA Container Toolkit、CUDA Compatibility、NCCL troubleshooting/diagnostics；vLLM stable online serving 与 production metrics 文档。
- 未部署 Kubernetes GPU 集群；未验证 cold start、探针行为、warmup、模型制品完整性、滚动升级、Canary、回滚、GPU OOM 或 NCCL 故障恢复。

## 修改与校验

- 直接替换 `book-24-llm-inference-engine/chapters/58-生产部署容器镜像模型加载健康检查滚动升级和灰度发布.md`。
- 正文与已确认大纲的 58.0–58.39 和全部子标题精确一致（43/43）；研究记录本地链接存在；代码围栏成对；无行尾空格；`git diff --check` 通过。
- 未运行自动化测试、benchmark 或 PDF 构建。
- 没有改动本册目录、大纲或其他章节。

## 后续

- 按章节顺序继续精修第五十九章及之后章节；本记录不代表第二十四册或从第六册开始的后续书册精修完成。
