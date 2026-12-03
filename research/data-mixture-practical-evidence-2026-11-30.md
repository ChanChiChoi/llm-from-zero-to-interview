# Data mixture 工程配比与实验边界证据（2026-11-30）

本文件只记录本轮正文使用的外部事实、来源与适用边界。

## 数据权重 manifest 的工程实现

**来源：** [Megatron Bridge 数据准备文档](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/data-preparation.html)，NVIDIA 官方文档，访问日期 2026-11-30。

**核实内容：** GPT 预训练配置支持加权的多数据源 blend；文档也给出按 `train`、`valid`、`test` split 分别声明来源与权重的 JSONL manifest 示例。这说明“把数据池、权重和 split 写进可追溯配置”是实际训练框架可表达的对象。

**边界：** 文档会随 Megatron Bridge 版本变化，具体字段、数据格式和行为需按项目锁定版本核对。配置权重不证明 sampler 的实际 token 计数完全相同，也不替代训练日志对账。

## Data mixture 方法地图

**来源：** [Rethinking Data Mixture for Large Language Models: A Comprehensive Survey and New Perspectives](https://aclanthology.org/2026.findings-eacl.15/)，Findings of EACL 2026。

**核实内容：** 综述将离线方法细分为启发式、算法优化和函数拟合；在线方法分为 min-max 优化、online mixing law 与其他路线，并讨论方法间的建模差异。

**边界：** 这是方法分类与研究地图，不是相同数据、模型、预算上的 head-to-head 结果。正文按团队可用训练资源和反馈信号组织方法，不把分类当成实际选择答案。

## 代理训练预测的适用边界

**来源：** [RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)，ICLR 2025。

**核实内容：** 论文用多个小模型在不同候选配比上训练，再回归预测未试配比的表现。论文报告的实验规模和结果绑定其语料、代理模型和目标评估。

**边界：** 用小模型挑选大模型候选依赖配比排序可迁移的假设。不能仅凭代理模型的单次排名就确定正式训练比例，应在更接近目标规模的条件下复验。

## 多语言配比证据

**来源：** [Scaling Laws for Multilingual Language Models](https://aclanthology.org/2025.findings-acl.221/)，Findings of ACL 2025；[ATLAS](https://arxiv.org/abs/2510.22037)，2025 年预印本。

**核实内容：** ACL 2025 工作报告在 23 种语言、5 个语系和 100 多个模型上的实验，并研究模型规模与采样比例的关系。ATLAS 报告 774 次多语言训练实验，覆盖 400 多种训练语言、48 种评估语言，并分析有方向的语言迁移关系。

**边界：** 语言间迁移和干扰可能不对称；研究覆盖范围、模型、tokenizer 和评估设置都有限定，不提供通用语言配比表。

## 混合训练中的重复暴露

**来源：** [Scaling Laws for Mixture Pretraining Under Data Constraints](https://arxiv.org/abs/2605.12715)，v2，2026-05-15，预印本。

**核实内容：** 作者报告 2,000 多次训练运行，研究多语言、领域专用和过滤语料与通用数据混合时的重复影响；在部分设置中，目标数据重复 15–20 次仍有目标验证收益，最优重复随目标池规模、预算和模型规模变化。

**边界：** 这是预印本且为特定模型、数据和目标条件下的结果；不能把 15–20 作为项目重复上限，也不能据此认为重复没有记忆或过拟合风险。

## 混合比例的非线性案例

**来源：** [Data Mixing Can Induce Phase Transitions in Knowledge Acquisition](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eee7ae5cf0c4356c2aeca400771791aa-Abstract-Conference.html)，NeurIPS 2025。

**核实内容：** 论文以合成传记数据和网页数据构造受控混合，报告知识记忆随模型规模或混合比例在特定条件下出现阈值变化。

**边界：** 该机制案例不能证明真实语料普遍出现相同相变；正文将其用于说明配比影响可能非线性，而非作为实际配方建议。

## 多目标权重方法

**来源：** [GRAPE](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e7bba023351f8262c22e3328e42645ec-Abstract-Conference.html)，NeurIPS 2025。

**核实内容：** 方法动态调整来源域权重，同时调整多个目标任务的权重；论文把其表述为 minimax 机制，并在 ClimbLab、SlimPajama 及多种目标评估上报告结果。

**边界：** 结果依赖论文中的来源域、任务、模型和 proxy 设置；其机制不等于所有基于验证反馈的权重优化方法。
