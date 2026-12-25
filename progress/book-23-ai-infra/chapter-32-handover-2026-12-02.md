# 第 32 章交接：自动扩缩容

## 当前状态

- 第 23 册顺序精修到第 32/63 章；下一个处理第 33 章，完成第 23 册前不进入第 24 册。
- 本章正文、章节契约和研究记录已更新；旧 progress 未读取。

## 本轮工作

- 将原稿中分散的指标清单、固定阈值、虚构审计门和大型 Python demo 改为围绕工作负载画像、SLO 容量、控制器、启动时延、供给、缩容和多租户协作的完整讲解。
- 增加明确标注为教学设定的容量演算；解释 QPS、token 负载、TTFT/TPOT/ITL、队列、GPU/KV 与 ready-to-route 容量的关系。
- 纳入 Kubernetes HPA、KEDA、Knative、vLLM、Triton、SRE、Kubernetes 1.37 scale-to-zero、Pod draining 的版本和证据边界。
- 新研究证据见 research/book-23-ai-infra/book23-inference-autoscaling-2026-12-02.md。

## 校验与遗留项

- UTF-8、最终换行、Markdown 围栏、链接、章节/契约标题一致性、行尾空白和残留旧 demo 检查通过；定向 git diff --check 通过。
- 公式源码与数学口径已审阅；未验证 GitHub 等目标平台的实际视觉渲染。按用户要求未构建 PDF；未运行代码或测试。
