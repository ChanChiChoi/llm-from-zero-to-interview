
# 第 19 章研究记录：训练配置管理（2026-12-02）

## 研究问题
核验常见配置组合/覆盖的实际语义、schema default 是否自动写入、实验追踪内容、PyTorch 确定性和可复现边界；重审旧稿中统一覆盖顺序、batch/world size 公式与 resume 固定字段列表。

## 主要发现
1. **Hydra** 以 Defaults List 组合配置，组合顺序会影响最终值；命令行 override 语法可改配置值或配置组。它的规则不等于所有平台的通用优先级，字段来源和强制策略仍需平台定义并记录。[Hydra Defaults List](https://hydra.cc/docs/advanced/defaults_list/)、[Hydra Override Syntax](https://hydra.cc/docs/advanced/override_grammar/basic/)
2. **OmegaConf Structured Config** 可依据类型声明做运行时类型校验；其具体类型转换和缺失字段语义是库行为，不能假设任意 YAML loader 都相同。[OmegaConf Structured Configs](https://omegaconf.readthedocs.io/en/latest/structured_config.html)
3. **JSON Schema** 的 `default` 是注释信息，不会在校验阶段自动为缺失实例字段赋值。平台必须由 resolver/应用程序显式物化默认值并记录来源。[JSON Schema Annotations](https://json-schema.org/understanding-json-schema/reference/annotations)
4. **MLflow Tracking** 以 run 组织参数、指标、起止元数据和 artifacts；tracking 能保存有用实验资料，但是否包含足够的代码/数据/环境/解析规则以重现任务，取决于平台是否额外绑定这些版本。[MLflow Tracking](https://mlflow.org/docs/latest/tracking/)、[MLflow Tracking API](https://mlflow.org/docs/latest/ml/tracking/tracking-api/)
5. **PyTorch reproducibility** 文档强调确定性算法的可用性受算子影响，严格设定可能报错或改变性能；浮点求和顺序和平台/版本差异会使 bitwise 一致无法普遍保证。随机种子只能控制可控随机源之一。[PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)、[PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
6. 常见 batch 关系 `global_batch = micro_batch × grad_accum × DP` 依赖字段定义：micro batch 是每个 data-parallel replica 每个 micro-step 的样本数，global batch 也是样本数口径。token batching、packing、变长样本或不同 DP 组定义应由训练框架与数据路径解释。
7. `image digest`、代码 commit、数据 snapshot 及最终配置 hash 提升追溯性，但不固定驱动、GPU、运行时、内核路径、非确定性和外部数据授权；secret 值不应复制进一般配置快照，需记录受控引用/版本。
8. checkpoint resume 兼容性不是静态通用字段集合。训练框架、checkpoint 格式、并行策略、保存状态、数据游标和可用转换路径决定能否恢复；应以兼容检查/显式迁移的决策结果记录。

## 对正文的修订决定
- 将旧稿的线性覆盖表述改为“应用特定组合规则 + 平台策略约束/拒绝/派生”，保存输入、解析结果、字段来源和 resolver/validator 版本。
- 区分 schema/type validation、cross-field semantic checks、resource feasibility 和 authorization/policy decisions。
- 删除 GPU 数等于 world size、固定 checkpoint immutable 字段表、复现覆盖率/审批阈值以及 audit demo。
- 保留有明确口径的 batch 公式，明确不等同于 token batch，并由任务 profile/框架验证。
- 区分原始配置、冻结最终配置、运行事实；canonical hash 是快照标识，不是对模型结果的证明。
- 补充 secret redaction、数据授权、环境版本、checkpoint 转换路径和统计/数值复现边界。

## 来源与未验证边界
来源为项目和标准官方文档，截至 2026-12-02 检索。Hydra、OmegaConf、MLflow、PyTorch 行为随版本变化，工程须跟随 lockfile 中的版本文档。未执行本仓库训练、配置框架示例或恢复流程；本次仅进行正文研究和静态 Markdown 校验。
