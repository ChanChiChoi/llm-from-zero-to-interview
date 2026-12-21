# 人设资料解析工件的来源与变换记录

## 研究问题与范围

核对在客服学习项目中，如何把合成 profile store、挑战样本、确定性 resolver、模型可见 profile 快照和人工审核包连成可复查的来源链；同时区分来源可追踪性与语义正确性、同意真实性和审核者身份认证。

- 检索日期：2026-12-18。
- 检索方式：搜索并阅读 W3C PROV-O / PROV-DM 官方规范，以及 NIST AI RMF Playbook 的 Transparency & Documentation 条目。
- 检索问题：provenance 如何表达输入实体、处理活动、派生输出与负责主体；AI 风险文档如何询问数据来源、转换、依赖和元数据。
- 范围限制：本次核验的是来源记录原则，不评估本项目合成偏好值是否正确，不提供真实个人资料治理或产品合规结论。

## 来源及其支持范围

### W3C PROV-O 与 PROV-DM

- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/)，W3C Recommendation。其实体、活动和代理模型及 `prov:used`、`prov:wasGeneratedBy`、`prov:wasDerivedFrom`、`prov:wasAssociatedWith` 等关系，可表达某活动使用输入并生成派生实体，以及责任代理与活动的关系。直接阅读 §3 起始术语和 §3.2 扩展术语；网页段落 222–226 说明使用、生成、派生和责任关系。
- [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/)，W3C Recommendation。§2.1 将 provenance 描述为活动对实体的使用与产出，并可关联代理；§2.2.2 说明 provenance 本身也可被当作实体继续追溯。它支持“保存输入、变换、输出和来源记录”的概念结构，不规定本项目必须用 RDF，也不规定文件 SHA-256 schema。

### NIST AI RMF Playbook

- [AI RMF Playbook: Transparency & Documentation](https://airc.nist.gov/docs/AI_RMF_Playbook.pdf)，核对 Transparency & Documentation 相关建议。其建议组织记录 AI 数据来源、起源、转换、增强、标签、依赖、约束和元数据，并询问处理流程是否满足数据集创建目的；它是风险管理 Playbook 的建议问题，不是对某个 JSON schema、解析算法或哈希门的强制标准。

## 对本项目的工程映射

1. `knowledge-persona-samples.draft-v0.4.json` 的 `profile_ref` 与 `profile_lookup_as_of` 作为待解析输入；`persona-profile-store.draft-v0.1.json` 是查找依据；`resolve_persona_profiles.py` 是确定性变换；`retrieved_user_preferences` 是生成给模型的 canonical snapshot；审核 packet 是再派生的实体。
2. 原始样本、资料 store、resolver 源码、解析输出和 review packet 分别记录 hash，可发现输入或变换代码变化并迫使重建审核包。v0.2 resolver 输出将 `dataset_extension_version` 更新为解析后工件版本，同时保存源工件版本、源 hash、profile-store hash、合同 hash 与 resolver script hash。
3. 响应 SFT 审核生成器使用相同 resolver 重新计算 profile snapshot；已预解析输入只有与当前 source/store/resolver 的结果完全一致才可形成 prompt。人工直接写入旧式 `profile_lookup` 不作为规范输入。

这些是项目内的数据 lineage 与防止输入漂移选择。它们不证明偏好资料代表真实同意、记录语义正确、审核者身份真实或样本可以用于现实业务。SHA-256 在此用于字节变化检测，不是签名、身份认证、授权或正确性证明。W3C/NIST 来源均未规定本项目必须采用这些字段、规则或准入门。

## 未验证边界

- 当前 profile store、样本、同意状态和偏好值均为人工合成测试资产。
- resolver 的确定性只针对给定 JSON 输入、当前代码和 store；目标容器或生产服务行为未验证。
- 原始状态与解析快照在审核 packet 中的一致性由本地代码校验，不代表人工 target 已正确。
- 本地 review packet 仍待人工审核；没有训练、模型行为或真实用户效果结论。
