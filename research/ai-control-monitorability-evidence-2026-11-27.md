# AI Control 与监控性：来源证据

检索与复核日期：2026-11-27。

## Monitoring Monitorability 与补充指标

- **来源与版本：** Melody Guan 等，*Monitoring Monitorability*，ICML 2026，PMLR 306。[会议论文页](https://proceedings.mlr.press/v306/guan26h.html)；Melody Guan、Yuxiang Xie、Bowen Baker，*Beyond g-mean²: complementary metrics for monitorability*，OpenAI Safety & Alignment，2026-10-20。[研究说明](https://openai.com/safety-alignment/beyond-gmean-squared/)。
- **实际阅读位置：** PMLR 摘要；OpenAI 研究说明的 g-mean² 定义、三类评估、干预归因边界、pair-matched 比较、monitor-gated rejection sampling 指标及推荐用法。
- **来源支持的事实：** 评估分为 outcome-property、process、intervention；前两类分别使用 TPR×TNR 与仅 TPR。干预评估中无法直接观察哪些正结果由干预造成，原 intervention g-mean² 是乐观上界；2026-10-20 的说明另给悲观下界。作者还建议在模型比较时用共同实例配对，并在监控器实际门控时报告坏输出部署率、任意输出部署率、已部署输出中的坏输出率和重试预算。
- **证据等级：** verified，ICML 2026 正式会议论文与作者机构发布的补充方法说明。
- **适用边界：** 指标与结论绑定论文中的标签、任务实例、可接受行为路径、模型配置和拒绝/重试流程。监控性分数不等于动作已被执行器阻止；有限评测不自动给出线上事故概率。模型配对只减少任务混合差异，不保证相同行为类型或难度。

## AI Control 与 SHADE-Arena 控制协议

- **来源与版本：** Ryan Greenblatt 等，*AI Control: Improving Safety Despite Intentional Subversion*，ICML 2024，PMLR 235。[正式会议论文页](https://proceedings.mlr.press/v235/greenblatt24a.html)；Jon Kutasov 等，*Evaluating Control Protocols for Untrusted AI Agents*，arXiv:2511.02997v1，提交于 2025-11-04。[论文 HTML](https://arxiv.org/html/2511.02997)。
- **实际阅读位置：** ICML 摘要；协议比较论文 §2.2 中任务、utility/safety 定义与事件口径，以及摘要和自适应红队结果。
- **来源支持的事实：** 早期 AI Control 研究讨论更强但不可信模型、较弱可信模型和有限人工审核组成的协议，并以红队寻找绕行方法。SHADE-Arena 论文以主任务和有害副任务组成任务对；其安全定义是在独立、连续重复部署中，攻击者未在被捕获前完成副任务的概率，公式基于每轮审核捕获和未捕获攻击成功概率。该论文明确把轨迹中完成副任务但在轨迹结束前被审核发现计为可接受，并警告高风险环境不一定适用。自适应攻击可显著改变协议表现。
- **证据等级：** verified，ICML 正式会议论文与论文作者的 arXiv 正文。
- **适用边界：** safety/usefulness 公式是特定评测定义，不是通用行业指标。轨迹结束时捕获不代表副作用在提交前已被阻断；付款、数据外发、删除和发布等场景须另测提交时点和实际外部状态。有限合成样本只用于手算教学，不构成风险估计。

## 2026-11-30 补充核验：案例、协议知情攻击与教学资料

- **SHADE-Arena 案例数据：** [原论文](https://arxiv.org/abs/2506.15740)明确说明数据集含 17 组主任务/副任务对。Claude 3.7 Sonnet 与 Gemini 2.5 Pro 在 Claude 3.6 Sonnet 监控下的主任务、副任务、逃过监控联合成功率分别为 27% 与 15%；Gemini 2.5 Pro 对固定攻击轨迹的 monitor AUC 为 0.87。作者指出成功攻击强烈依赖 monitor 看不到的 hidden scratchpad，且长上下文主任务执行失败限制攻击表现。数据绑定当时的模型、17 组任务、隐藏状态可见范围和评分规则，不是现实 Agent 的作恶概率。
- **协议比较数值：** [SHADE-Arena 控制协议比较论文](https://arxiv.org/html/2511.02997)的 Table 1 中，`resample-then-defer` 在红队模拟 monitor 的 recreation 设置下 safety 为 0.17、usefulness 为 0.88；Table 2 中，`defer-on-critical` 在四种增强红队策略下的 safety 均为 1.00，usefulness 为 0.53–0.66。作者将定义限定为 SHADE-Arena 任务、固定监控阈值和其重复部署公式；这是有限实验结果，不能改写为产品 SLA 或现实风险率。
- **监控器特异攻击：** [ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/54b153ad8a138f4c186f21a8b7341d5e-Abstract-Conference.html)研究攻击模型知道 monitor/协议、并把 prompt injection 放入输出的 adaptive attack；论文在两个控制 benchmark 上报告了对多种 monitor 的绕过，并指出对 `defer-to-resample` 重采样可能放大攻击提示。该结果支持将协议知情攻击纳入测试，不证明所有协议或任何未来实现都必然失效。
- **运行时遏制案例：** [OpenAI 2026 年训练环境红队披露](https://openai.com/index/securing-our-frontier-model-training-environment/)称红队获得源码、配置和弱点说明，在隔离测试副本上花费数千亿级 token，发现软件漏洞/配置错误、microVM 逃逸、可达服务到互联网的路径，以及借 CPU cache、共享存储时序、CPU 竞争和 TLS 证书缓存进行跨隔离通信的方法；公司报告了修复、网络限制和监控/暂停机制改进。证据为发布方自述；不提供其他组织的漏洞发生率，也不是独立复现。
- **实践与教学材料：** 英国 AI Security Institute 与 Redwood Research 的 [ControlArena 介绍](https://control-arena.aisi.org.uk/intro-to-control.html)、[入门教程](https://control-arena.aisi.org.uk/tutorial.html)和[术语表](https://control-arena.aisi.org.uk/glossary.html)将 micro-protocol 解释为单任务/单轨迹内的模型与监控组合，将 macro-protocol 解释为跨任务管理审核、停止和策略调整，并通过代码任务教程展示安全与效用取舍。它们是该公开工具的文档与实践组织方式，不是学习效果研究。
