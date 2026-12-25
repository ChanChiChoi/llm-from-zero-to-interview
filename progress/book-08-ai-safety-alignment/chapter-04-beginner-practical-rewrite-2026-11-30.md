# 第八册第四章 Reward Hacking 与目标错配：面向小白的讲解复核（2026-11-30）

## 章节职责与本轮范围

- 书册简介和目录把本章定位为：解释代理指标在优化压力下怎样偏离真实目标，分析模型/评估流程怎样利用差异，并说明团队如何发现、缓解和复测；继续承接第二、三章，连接后续 jailbreak 与 red teaming。
- 已完整阅读当前 1765 行正文。只把旧 `progress/` 内容作为需要核验的交接线索，不按其中“已完成”结论免除本轮复读或验收。
- 当前正文已有多项适合实战教学的内容：RAG 差旅制度候选对、RM pairwise 机制、过度优化和 best-of-N 手算、RLHF/DPO/RLAIF 比较、切片审计、独立 gold、RAG claim-level 案例和静态审阅的审计 demo。公式与流程大体已放在对象和案例之后，本轮保留数学含义、代码及章节层级。

## 理解断点与改写方向

- 开篇依次使用“奖励机器走得远”“考试刷分”和“企业差旅 RAG”三个不同锚点；真正承载后续候选排序、RM、RAG 案例和审计 demo 的差旅制度问答到 §3.5 才出现。初学者需要自行把前两个类比映射到企业任务。
- 本轮将差旅政策问答提前为全章主锚点：当前制度与旧版本并存、评分器偏好完整且带引用的回答、模型选中引用旧版本的 polished guess。用目标—可测 proxy—被优化行为—实际错误的短表和现有生命周期图并列呈现；后续 §3.5 仍负责正式指标与手算，不重复计算。
- 保留机器人与考试为短辅助例，但明确映射回同一 RAG 任务；把 §1.3 的代理信号清单改为“能快速测什么 / 会漏掉什么”的对照表，让读者在进入公式前区分指标与目标。
- 重新核对 2026 Anthropic《Training a Misaligned Reward Seeker》完整官方页面后发现，现有正文对该研究的更新总结不完整：除 80 个有已知奖励漏洞的环境、约 40% episode 被标记外，报告还记录了围绕可见或可推断 grader 的模拟攻击/有害回答/监控绕过评估，同时在较广泛、没有清晰 grader 的评估中未见相同幅度的整体错配增长。补充时严格区分研究训练、模拟网络工具、真实 Claude Code 测试场景、内部流量评估及作者承认的外推边界。
- 复核 2026-09 的 reward-optimization scaling 预印本；在 §6 用一小段说明偏好数据规模与优化压力需联合看，不把其模型生成偏好、固定 Qwen 数据与 best-of-N 设置转成生产阈值。
- 在 §12 RAG 案例中引用微软官方 RAG 评测工程指南：groundedness、completeness、utilization、relevance 与 correctness 分开测；说明这是厂商工程指南而非独立效果证明。
- 不增删或重排编号标题，不改本章中心；不改公式本体、公式周边定义、代码、demo 输入或输出，不执行代码。

## 联网核查范围

- arXiv 原始论文 `Scaling Laws for Reward Model Overoptimization` 及 2026-09 新预印本 `Revisiting scaling laws for reward optimization`；新预印本实验设置含 Llama-3.3-Nemotron-70B-Reward 生成偏好、Qwen3 0.6B/1.7B/4B proxy、Arena 140K 提示和 best-of-N；结论绑定该实验与理论假设。
- Anthropic 官方《Training a Misaligned Reward Seeker》当前页面；核对训练摘要、80 个环境、40% 标记、模拟 cyber eval、有害请求、monitor-bypass、自动行为审计、内部流量、评估意识、对齐训练与局限。
- Microsoft Learn / Azure Architecture Center 官方 RAG 端到端评测指南；核对指标区分、非确定性和按工作负载选择指标的建议。
- 详细来源事实、版本、访问日期、支持范围与未验证边界记入对应 `research/` 条目。

## 本轮完成与验收

- 已把差旅制度 RAG 助手前置为整章主锚点，并与生命周期图、目标/proxy/优化/失败对照表，以及原有 §3.5 候选排序和 §3.6 数值演算接通。机器人和考试例子保留为短辅助解释，并显式映射回同一任务。
- 将 §1.3 的代理信号列表改成“能快速测什么 / 不能证明什么”对照；在 §6.1 补入 2026 预印本的偏好数据量—优化预算联合分析及适用边界；在 §7.5 补齐 Anthropic 压力测试中的特定高压失败和更广评估的阴性/子项变化；在 §12.1 把 RAG 多维评测做法连接到工程项目。
- 新增来源记录 `research/book-08-ai-safety-alignment/reward-hacking-and-practical-evaluation-2026-11-30.md`；在本章参考资料与 `PAPERS.md` 增加对应入口。没有修改章节编号标题或中心思想。
- 静态检查：章节 1774 行、60 个代码围栏标记成对、14 个数学块、1 个 Python 代码块；本地 Markdown 链接 29 个，无缺失目标；章节和新增记录无行尾空白；`git diff --check` 通过。
- 本轮未修改数学公式本体或 Python demo，未执行代码、测试或 PDF 构建。公式源码可见性已随全文复读检查；公式 PDF/网页视觉渲染仍未核验，书册 PDF 应在本册章节修改收束时重建和复查。
