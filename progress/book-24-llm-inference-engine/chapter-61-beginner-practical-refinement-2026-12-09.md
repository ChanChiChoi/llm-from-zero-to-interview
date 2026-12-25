# 第 61 章正文精修记录

- 日期：2026-12-09。
- 文件：`book-24-llm-inference-engine/chapters/61-mtp与多token预测.md`。
- 模式：主题思想不变重写，直接替换正文；保留已确认大纲中的 61.0–61.13 标题和顺序。
- 读者目标：让初学者能沿一条推理请求讲清 MTP 从候选产生到 target 核验、状态提交和回退的过程，并能据指标分析部署取舍。

## 重写诊断与决定

旧稿虽区分训练目标和 serving 算法，但开头较快进入公式与状态术语；A/B/C/D 示例没有充分串联训练、候选核验和工程测量；随机采样只提醒“遵守校正规则”，没有说明拒绝时的具体分布修正；也容易让读者把候选全拒绝误解为 runtime 故障。

本轮使用组合锚点：先沿普通 decode 的串行请求建立直觉，再用候选核验流程图与单轮 token 轨迹走查接受前缀和第一个分歧；之后用并行头/串联模块对照解释 MTP 训练结构，用两 token 概率例子解释标准随机 speculative sampling，并以正式状态/临时状态表梳理 KV、grammar、stream、usage 与工具动作的提交边界。接受长度示例置于机制之后，并明确它不是 speedup；最后给出 vLLM 文档配置形状、target-only 对照和按负载测量的验收步骤。

有意纠正的边界：候选不一致属于正常算法路径；标准 speculative sampling 在首个拒绝点仍能由 target 校正后继续。MTP 架构、checkpoint、候选深度、引擎兼容性与在线收益分别按具体来源和版本判断，不将论文数字或单一厂商环境推广为通用结果。

## 研究与证据

- 新增来源及其支持范围：[第 61 章研究记录](../../research/book-24-llm-inference-engine/book24-mtp-inference-evidence-2026-12-09.md)。
- 核对 Gloeckle 等人的 ICML 2024 MTP 论文、DeepSeek-V3 技术报告、Leviathan 等人的 speculative decoding 论文、vLLM 当前 MTP 与 acceptance metrics 文档，以及 vLLM 2026-08-23 工程博客。
- 命令来自 vLLM 当前文档示例；未下载权重、启动服务、验证 checkpoint、跑 benchmark 或检查线上状态回滚。

## 静态验收与交接

- 正文锚点与已确认章节大纲逐项匹配：14/14，顺序一致。
- 本地研究记录链接存在；代码围栏闭合；显示公式和行内公式分隔符成对；未发现行尾空格。
- 未运行测试、构建或 benchmark。
- 第 61 章正文完成。下一章继续第 62 章《EAGLE 与 EAGLE-3：附加候选头如何进入验证流程》；不据此声明第二十四册完成。
