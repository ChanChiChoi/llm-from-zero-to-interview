# 第 38 章 模型仓库：权重、tokenizer、配置、adapter 和量化版本

本章位于数据平台之后，讲大模型资产如何从训练/微调产物变成可审计、可加载和可部署的具体模型修订。中心对象是由权重、tokenizer、配置、代码/处理依赖和元数据共同定义的模型 bundle，以及从 base model 到 adapter、merge、量化和 runtime 兼容包的派生关系。读者要理解“文件存在”不等于“模型修订可用”：每个发布引用都须固定版本身份、内容完整性、组件绑定、安全来源和目标环境兼容证据。章节不重复第34章的灰度/回滚流程、第37章的数据版本治理、第39章通用 Artifact lifecycle、第40章通用 experiment tracking，也不讲第二十四册的推理引擎内部实现。

## 38.0 范围与学习结果

说明模型仓库的角色、前置知识和边界。读者应能区分逻辑模型、具体 ModelVersion、物理 artifact bundle、可变 alias 和部署实例；解释权重、tokenizer、config、adapter、quantized model 之间的绑定；为目标 runtime 设计有证据的兼容检查。研究入口包括 MLflow Model Registry、Hugging Face Hub/Model Cards、Safetensors、Transformers、PEFT 和 vLLM 官方资料；示例不代表某个唯一产品方案。

## 38.1 模型仓库管理的对象

解释训练 checkpoint、发布模型修订、tokenizer/config、adapter/量化派生资产、model card、evaluation evidence 和部署引用各自是什么。区分模型仓库的资产注册/定位/治理能力与对象存储的文件保存能力，并指出通用 artifact 管理由第39章承接。

## 38.2 Model 与 ModelVersion：可变别名与不可变修订

说明逻辑模型系列与具体修订的关系；部署、评测、训练恢复都应能够指向具体版本和内容身份。解释 branch/tag/alias 等人类友好引用可移动，而 commit/version/digest 用于固定解析结果；以 MLflow alias 和 Hub commit resolution 为例说明其差别。

## 38.3 模型发布包：权重、tokenizer、config 与附属文件

把可加载模型描述为一组相互约束的文件和元数据，而非孤立的权重文件。说明 tokenizer vocabulary/特殊 token/chat template、model config、生成接口、预处理或多模态组件怎样影响行为；指出模型仓库可保留运行契约，但服务侧部署参数和逐请求行为属于 serving platform。

## 38.4 权重清单、分片和完整性校验

讲解大模型 checkpoint 的分片、索引/manifest、文件大小与 checksum 的作用；区分文件级完整性、版本身份和来源真实性。说明断点续传、复制、缓存和镜像副本需校验内容一致，不能以路径或文件名替代校验。

## 38.5 Safetensors、pickle 与加载安全

解释 Safetensors 面向张量数据的安全序列化定位，与可能在反序列化时执行代码的 pickle 风险差异。强调格式安全不等于模型包整体可信：配置/远程代码、依赖、来源、签名、权限和安全扫描仍需审查；需执行 custom remote code 时固定 revision 并审阅代码。

## 38.6 Tokenizer、chat template 与模型行为绑定

说明 token 到 ID 的映射、special token、终止 token、chat template 和多模态 processor 会改变模型可见输入/输出协议。仓库记录精确版本与内容身份，并与对应权重绑定；不以名称相同或“加载成功”证明语义兼容。

## 38.7 Model config 与架构契约

讲清 config 中的架构标识、层/维度、位置编码和词表等信息如何决定权重解释及运行组件选择。区分训练结构配置、tokenizer 处理配置和部署时运行配置；schema 合法不代表所需 runtime 实现了该架构。

## 38.8 Adapter：依赖 base model 的增量资产

解释 LoRA/PEFT 类 adapter 保存的是增量参数及其配置，必须绑定准确的 base model revision、目标模块和方法参数；说明共享 base 带来的存储收益与加载/兼容管理成本。不要把 adapter 单独宣称为完整模型。

## 38.9 Merge：生成新的模型修订

说明 merge 是一次产生新权重的转换活动：输入 base revision、adapter、工具/配置和输出 checksum 都要进入 lineage。比较动态挂载 adapter 与 merge 后模型的运行/存储差异；指出 merge 可能失去动态切换/禁用 adapter 的能力，且具体方法/设置不总可合并。

## 38.10 量化：来源、配置与派生权重

区分推理时/加载时量化与预先生成的量化 checkpoint。记录来源修订、算法/格式、粒度与相关参数、量化工具版本及硬件/runtime 目标；量化结果作为独立派生修订管理，并在同一评估任务上比较质量、内存、延迟和吞吐，不能预设通用收益或质量门槛。

## 38.11 Runtime 兼容性矩阵

把兼容性表达为模型架构/权重格式/tokenizer/adapter 或量化格式与 runtime 版本、硬件、驱动及并行方式的组合检查。结合 vLLM 支持表说明支持面随版本变化；区分公开声明、静态元数据核对和目标环境加载/smoke 验证，不将静态兼容标签写成性能保证。

## 38.12 训练、评估与部署血缘

串起来源模型、训练 run/checkpoint、adapter/merge/量化转换、model version、评估结果与部署引用。说明每次转换都是新的 provenance 边和 artifact 身份；数据版本与训练参数细节由第37章和第40章拥有，仓库负责固定这些关联。

## 38.13 Model Card、机器元数据和评估报告

区分面向人的 model card 与支持验证/部署的机器可读 manifest/registry metadata。Model Card 可记录用途、局限、数据、许可证和评估信息，但描述不自动成为授权或准入结论。评估报告需链接到精确模型修订、tokenizer/runtime/评估集与运行配置；第41章继续讲评估方法和报告生成。

## 38.14 权限、许可与安全审核

说明权重下载、部署、导出、查看限制元数据和操作 alias 等权限是不同动作；记录模型来源与许可证、代码/文件扫描结果、审批和使用范围。区分仓库自身授权执行与模型使用方对许可证/风险的审核责任，不把公共可下载等同于任意用途可用。

## 38.15 版本状态、别名与回滚

说明候选、已验证、可部署、已弃用等状态是平台策略，而非通用固定状态枚举；alias 可作为指向具体版本的可变逻辑引用。发布/回滚系统应审计 alias 解析结果和变更者，并让部署记录固定实际版本；生命周期切换细节承接第34章。

## 38.16 生命周期和删除保护

围绕候选 checkpoint、活跃修订、冷存储和可删除资产说明保留策略。删除前查询部署、回滚、训练/评估 lineage 与审计依赖；区分元数据保留、文件归档和物理删除，说明策略需要同时考虑成本、合规、再现和数据/模型使用限制。

## 38.17 仓库与训练、评估、推理平台接口

按消费者讲接口契约：训练平台注册 checkpoint 与来源；评估平台读取精确修订并写回带版本引用的报告；推理平台解析目标 alias、检查 bundle/runtime 矩阵、获取授权和 artifact digest，再部署具体修订。强调服务部署不应仅凭 `latest` 或文件路径加载。

## 38.18 贯穿案例：候选模型到可部署修订

以教学情境展示候选 checkpoint 经注册、组件绑定、文件校验、adapter/量化派生、兼容性检查、评估和权限审批后发布的过程。使用一个简单流程图或表格串起身份、证据、异常分支和回滚引用；明确示例不代表生产 benchmark 或通用阈值。

## 38.19 面试讨论的判断顺序

给出围绕资产身份、内容完整性、依赖绑定、来源安全、目标 runtime、评估证据、权限/状态、下游解析和生命周期的设计推理顺序。通过 adapter base 错配、mutable alias 漂移、remote code 风险、量化后退化等追问展示故障处理和成本收益。

## 38.20 常见误区

纠正把对象存储当模型仓库、把 alias 当不可变版本、仅校验权重而遗漏 tokenizer/config、认为 safetensors 自动令整个模型安全、把 adapter 当独立模型、认为 merge 可逆/总可用、将量化标记视为兼容或性能证明、把 model card 当审批和部署门禁等误解。

## 38.21 练习

要求读者设计一个多文件模型 bundle manifest；说明如何 pin Hub revision 和 alias；比较动态 adapter 与 merge 的资产关系；为某目标 runtime 构造兼容检查矩阵；识别量化评估中无法公平比较的变量；并描述来源代码、许可证和模型版本变更的审核证据。

## 38.22 本章小结

收束 Model/ModelVersion、bundle、内容完整性、tokenizer/config 绑定、adapter/merge/量化派生关系、runtime compatibility、评估关联、权限与生命周期。强调可部署对象应是经过验证的具体模型修订，而非漂移的路径或别名，并指向第39章通用 Artifact 管理。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-model-registry-artifact-compatibility-2026-12-02.md)。
