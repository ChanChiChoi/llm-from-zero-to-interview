# Persistent Workspace 与 Agent 状态边界：2026-12-07 证据复核

检索日期：2026-12-07。此记录复核书稿中工作区、Git 文件状态、会话恢复、派生索引新鲜度和共享编辑的外部事实。来源限于官方产品/技术文档、课程材料和论文原文。没有运行 Agent、Git 教学示例或 benchmark。

## 当前证据

| 主题 | 来源和支持事实 | 边界 |
|---|---|---|
| OpenAI Agent 会话与环境 | [Pre-warm sandboxes](https://developers.openai.com/api/docs/guides/agents-api/environments/prewarmed)，2026-12-07 访问。环境是 Agent 工具运行的 workspace，session 保存 Agent 配置与 conversation；当前文档说新建共享环境最多 128 个 session 可连接，共享文件、进程、包和环境配置，每个 session 各有 conversation history。旧环境可能仍是单 session 生命周期。 | 属于该 API 的环境合同，不能外推到其他 Agent 产品；共享环境会让一方文件修改对其他 session 可见。 |
| Codex Cloud task 状态 | [Using Codex Cloud](https://help.openai.com/en/articles/20001545-using-codex-cloud)，2026-12-07 访问，页面显示 2 天前更新。每个 Cloud task 独立工作区；恢复同一 task 可继续未完成工作，新 task 不恢复另一 task 的未提交修改。默认 VM 状态从最近一次 turn 启动或 task 恢复后最多 7 天可恢复，并非 conversation-history TTL。 | 只适用于该产品当前帮助页所述功能；计划、权限及未来产品合同可能变化。 |
| Git 三种文件状态 | [Git User Manual](https://git-scm.com/docs/user-manual.html)，2026-12-07 访问，当前手册标注 Git 2.56.x。HEAD 与 index/working tree 可分别对比；<code>git diff --cached</code> 是 HEAD 与 index 的差异，<code>git diff</code> 是 index 与工作树的差异；<code>git add</code> 加入执行时的文件内容，后续修改需重新 stage。 | 说明 Git 自身数据模型，不保证 Agent task、外部工具或 CI 的存储语义。 |
| 多个 Git 工作目录 | [git-worktree reference](https://git-scm.com/docs/git-worktree)，2026-12-07 访问。一个仓库可有多个 worktree；部分状态如 HEAD 和 index 按 worktree 分开管理，仓库对象数据库共享。 | 同仓库不代表同一工作树或相同的 Agent 会话和外部运行状态。 |
| 派生文件视图的新鲜度 | Hua et al., [StagedWorkspace](https://arxiv.org/abs/2608.18050), arXiv:2608.18050v1，2026-08-18。摘要提出把 parsed records 和 review diffs 绑定到原生文件 content hash；论文给出具体设计和固定 harness 下的实验。书稿只采用“派生视图需标明来源版本”的工程问题与一种设计范例，不写实验提升数字。 | 这是 under review 预印本与特定系统/benchmark，不能作为通用标准或普遍收益保证。hash 只能标识内容版本，不证明语义正确。 |
| 用户运行中编辑代码 | Tan et al., [SWE-Touch](https://arxiv.org/abs/2608.02499), arXiv:2608.02499v1，2026-08-03。摘要报告在受控任务中注入 validated Counter-Edits 后，SWE-bench Verified 的平均 resolve rate 下降 7.7 个百分点；轨迹分析提到未重新检查工作区和未针对新状态测试。书稿只据此提醒要查看最新 diff 并验证，不将数值外推到真实协作。 | 预印本与模拟冲突编辑的设定；不代表用户真实编辑分布或所有 Agent 产品。 |
| Git 教学组织样本 | [MIT Missing Semester 2026：Version Control and Git](https://missing.csail.mit.edu/2026/version-control/)，2026-12-07 访问。课程从文件快照和 staging area 的作用讲起，再引入命令。 | 作为解释顺序的公开样本，不是某种讲法效果的实验结论。 |

## 教学组织选择

章节围绕一个具体问题——Agent 的旧 patch 和旧测试结果是否还能用于用户刚修改的文件——组合事实来源表、Git 命令、恢复步骤、交接样例和面试回答。正文中不展开 benchmark 数字与论文方法细节，以保证重点落在工作区核对和版本化验证上。

## 未验证边界

- 未在具体 OpenAI/Codex 租户验证环境共享、权限、配额或保存策略。
- 未运行 Git 命令示例；命令含义按官方手册核对。
- 未复现实验论文结果；论文只支撑其特定设置下的观察和设计范例。
- workspace、恢复窗口、产品功能和数据保留合同会变化；生产系统须对照部署日的当前官方文档。
