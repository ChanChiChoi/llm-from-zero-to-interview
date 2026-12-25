# 第 38 章：模型仓库：权重、tokenizer、配置、adapter 和量化版本

第 37 章说明训练数据怎样被固定、追踪和监控。本章转向训练产出的模型资产：训练任务写出 checkpoint 后，如何把它登记为一个可识别、可验证、可评估、可加载和可回滚的模型修订？

核心判断是：一个可部署模型不是一组权重文件。权重必须和架构配置、tokenizer、模板、adapter 或量化信息、来源记录以及目标 runtime 的兼容证据一起管理。模型仓库负责给这些资产稳定身份和关系；对象存储只是其中一种文件保存后端。

## 38.0 范围与学习结果

本章聚焦模型仓库（model registry）及其模型资产契约。读完后，你应该能够：

1. 区分逻辑模型、具体 ModelVersion、文件 bundle、可变 alias 和部署实例。
2. 解释权重、tokenizer、配置、adapter 与量化产物为什么需要绑定和分别校验。
3. 追踪一个模型从训练 checkpoint 派生到 adapter、merge 或量化版本的来源关系。
4. 针对一个具体 runtime 设计兼容性验证，而不是只看格式标签。
5. 说明安全、权限、评估和生命周期证据如何进入候选模型发布流程。

第 34 章讲灰度发布和线上回滚策略；第 37 章讲数据版本；第 39 章讲跨类型的 artifact 管理；第 40 章讲训练实验记录；第 41 章讲评估平台。本章讲模型本身的身份、组成、派生和仓库契约，不替代这些章节。

## 38.1 模型仓库管理的对象

模型仓库要管理的不只是“权重文件”。它通常会连接下面这些对象：

| 对象 | 作用 | 示例 |
| --- | --- | --- |
| Model | 一条逻辑模型产品线 | `assistant-chat`、`embedding-general` |
| ModelVersion | 这条产品线中的一个固定修订 | `assistant-chat:42` |
| Model bundle | 加载模型所需的一组权重和配套文件 | 权重分片、index、config、tokenizer、processor |
| Derived version | 从一个或多个模型资产转换出的新产物 | LoRA adapter、merge 后模型、量化 checkpoint |
| Evaluation record | 某个精确修订在某条件下的检查结果 | 离线质量报告、加载 smoke 记录 |
| Deployment reference | 某环境当前实际加载的模型修订 | `prod` alias 解析到 `assistant-chat:42` |

仓库一般在 metadata store 中管理身份和关系，在 artifact store 中保存文件，并提供注册、查询、校验、权限和生命周期接口。文件放在对象存储里不等于已经建好了模型仓库；反过来，仓库也不一定要复制所有文件，它可以引用经过校验的只读 artifact 地址。

## 38.2 Model 与 ModelVersion：可变别名与不可变修订

`Model` 表示一个逻辑系列；`ModelVersion` 表示一次明确的模型修订。评估、部署、训练恢复和问题排查都要能指向具体修订，而不是只说“assistant 模型”。

例如，一个服务别名 `production` 可以在某一天指向 `assistant-chat:42`，之后再改指向 `assistant-chat:43`。alias 便于运维把“当前生产模型”作为一个可移动入口，但它本身不是固定版本。MLflow Model Registry 也将 model version 和 alias 分开，并说明 alias 可以重新指向另一个版本；因此训练或部署记录应保存 alias 在解析时实际指向的版本。[MLflow Model Registry](https://mlflow.org/docs/latest/registry/)

在外部模型 Hub 上也有类似问题：分支名如 `main` 可以继续前移。Hugging Face Hub 支持先把 branch/tag 解析成 commit hash，再把同一 commit 用于后续下载。固定 revision 能避免文件在两次下载之间悄悄改变，但还需要自己的文件 manifest 和完整性校验。[Hugging Face Hub revision resolution](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)

因此，仓库可同时提供两种引用：

- **不可变引用**：ModelVersion、Hub commit、artifact digest，用于复现和审计。
- **可变引用**：alias、渠道名或环境指针，用于把流量/工作负载切换到目标版本。

部署服务可以读取 alias，但发布记录应保存最终解析结果。若 alias 在服务重启后变化，服务启动时应能说明自己加载了哪个修订，而不是只记录 alias 名称。

## 38.3 模型发布包：权重、tokenizer、config 与附属文件

一个模型 bundle 是一组共同决定模型如何被解释和运行的文件。具体字段会随模型类型变化：

| 文件类别 | 常见内容 | 作用 |
| --- | --- | --- |
| 权重 | 单文件或多个分片 | 保存参数张量 |
| 权重索引 | shard index 或 manifest | 把张量名映射到对应分片 |
| 架构配置 | `config.json` 或等价结构描述 | 告诉加载器使用什么架构及尺寸 |
| Tokenizer/processor | vocab、merge 文件、special tokens、图像/音频处理配置 | 定义输入输出表示和多模态预处理 |
| 对话模板 | chat template 或消息格式说明 | 把角色消息序列化成模型可识别的 token 输入 |
| 生成默认值 | generation config 或等价项 | 保存适用于该模型的默认生成设置 |
| 自定义代码 | 自定义架构或处理器实现 | 扩展框架未内置的模型加载路径 |

这些文件不必全部由仓库亲自生成，但发布时应说明哪些是必需、哪些是可选以及它们的版本身份。模型库的默认值、平台部署覆盖值和调用方请求参数也要区分：仓库保存模型可解释和可加载的契约，线上服务参数由部署/服务层控制。

如果只更新 tokenizer、chat template 或 processor，权重可能没有变化，但用户看到的模型行为仍可能改变。因此，这类变化要么创建新的 ModelVersion，要么明确说明该变化不属于版本身份并记录其独立版本；不能让同一发布身份悄悄变成另一种输入输出协议。

## 38.4 权重清单、分片和完整性校验

大型 checkpoint 常由多个 shard 组成。加载端通常还需要一个权重索引，才能从参数名找到所在分片。仓库的 manifest 至少要能关联：

- 文件路径或只读对象版本；
- 每个文件的大小和校验和；
- 分片索引及其对应的权重版本；
- 整套 bundle 的逻辑修订和创建来源；
- 上传、复制和读取时的校验结果。

文件路径只说明去哪里找，文件名也可能在覆盖后保持不变。校验和可发现内容变化或传输损坏，但不能单独证明文件来自可信来源。需要可信来源时，还要结合权限、受信任的提交/签名、来源记录或供应链验证。

缓存和跨地域复制也要服从同一 bundle identity：复制任务完成后校验目标文件，模型加载使用固定 manifest，而不是扫描一个目录并猜测哪些文件属于该版本。多分片权重如果缺一片、混入另一版 shard 或索引指错，可能表现为加载错误，也可能直到推理时才暴露，因此应尽量在进入候选状态前发现。

## 38.5 Safetensors、pickle 与加载安全

Safetensors 是面向张量的序列化格式，设计目标之一是相对于 pickle 安全地保存和读取张量。pickle 文件在反序列化时可能调用 Python 对象或执行代码，不能把不可信的 pickle 权重当成普通数据读入。[Safetensors documentation](https://huggingface.co/docs/safetensors/index)、[Hugging Face pickle scanning](https://huggingface.co/docs/hub/security-pickle)

格式安全只覆盖模型包的一部分：

1. safetensors 文件不能保证模型仓库中的配置、tokenizer、安装依赖或自定义代码安全。
2. checksum 能验证内容是否与期望一致，但不说明期望内容本身可信。
3. 恶意或错误的配置可能指向意外架构、资源消耗或不受支持的加载路径。
4. 使用 `trust_remote_code` 会加载远程自定义实现；应审阅来源代码并 pin 到具体 revision，避免后续同名仓库代码改变后静默运行新版本。[Transformers: Loading models](https://huggingface.co/docs/transformers/v5.5.2/en/models)

模型仓库可以记录格式、扫描结果、来源和审批状态；真正的执行隔离、依赖沙箱、密钥保护与运行时权限应由加载环境和安全平台共同提供。

## 38.6 Tokenizer、chat template 与模型行为绑定

Tokenizer 把文本映射成 token ID；反向解码时再把 token ID 转回文本。模型学到的是 token 序列，不是文件里看起来相同的自然语言字符串。若加载了不同的词表或特殊 token，文本可能映射成不同 ID，模型看到的输入也就不同。

chat template 则定义一轮轮消息怎样编码为 token 序列，例如角色边界、轮次结束标记、工具调用结构。它通常不改变权重，却会改变模型实际接收的 prompt 格式。多模态模型还可能需要图像、音频或视频 processor，决定原始媒体怎样变成模型输入。

仓库需要把这些配套对象和模型修订关联起来：

| 组件 | 需要固定的身份 | 错配后可能发生什么 |
| --- | --- | --- |
| Tokenizer | vocab、merge 规则、special token 配置 | token ID 语义改变，输入/输出解码不一致 |
| Chat template | 模板版本或内容 digest | 角色边界、工具调用或轮次结束格式改变 |
| Processor | 预处理代码/配置及媒体规范 | 模型输入的裁剪、归一化或编码与训练不一致 |
| Generation defaults | 适用的默认参数和 stop 约定 | 生成停止或默认采样方式改变 |

这些影响需要根据模型和调用路径验证，不能仅凭“权重加载成功”判断兼容。不同模板产生的 token 序列可通过读取实际序列来核对；评估输出协议则由第 41 章按任务设计。

## 38.7 Model config 与架构契约

Model config 让加载器知道权重张量对应哪类结构，以及结构尺寸和位置编码等信息。配置中常见架构名、层数、隐藏维度、注意力头数、词表大小、RoPE 参数、上下文上限、权重 dtype 或量化信息。具体字段由模型实现定义，不应把某个 Transformers config schema 当成所有 runtime 的共同标准。

仓库应检查配置和权重是否属于同一修订，并标明所需模型实现。配置中写着某架构名，不代表目标 runtime 已实现它；权重形状也不能证明配置语义正确。对于自定义架构，还要关联代码版本和所需依赖。

尤其要区分：

- **架构配置**：模型类如何解释参数；
- **Tokenizer/processor 配置**：原始输入怎样变成模型输入；
- **服务部署配置**：在某个 runtime 上使用多少资源、如何组 batch 或设置请求限制。

其中，架构配置和处理组件属于模型资产契约；服务资源和调度配置属于推理平台。第 24 册会讲 engine 内部执行机制。

## 38.8 Adapter：依赖 base model 的增量资产

LoRA/PEFT adapter 保存的是相对基础模型的一组增量参数和配置。它通常比完整权重小，但需要加载正确的 base model 才能解释。Hugging Face PEFT 的 checkpoint 中包含 adapter 权重与配置；配置可以记录 `base_model_name_or_path`、revision、adapter 类型和目标模块等信息。[PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)

仓库至少要关联：

1. adapter 自身的版本和权重 digest；
2. 精确的 base model 修订，而不只是仓库名；
3. adapter 方法、目标模块及关键配置；
4. 产生它的训练任务和数据版本引用；
5. 适用的 tokenizer/config 与加载方式；
6. 独立评估结果和 runtime 兼容状态。

两个 base model 即使名字相同，权重修订也可能不同；两个模型架构同名，也不保证 target module 或参数形状匹配。因此仓库应验证完整兼容关系，而不是只比对一个模型名字。PEFT 也允许将 adapter 加载到已有模型；这一能力不意味着任何 adapter 都可与任何 base model 组合。[Transformers PEFT guide](https://huggingface.co/docs/transformers/peft)

## 38.9 Merge：生成新的模型修订

把 adapter merge 到 base model，会把增量参数写入一套新的模型权重。新的权重不能继续沿用 base model 的 ModelVersion，因为其内容已不同；它是由 base revision 和 adapter 经一次转换产生的新修订。

转换记录要保留输入 base、adapter、merge 工具/版本、配置、输出 manifest 和校验和。运行时挂载 adapter 与预先 merge 的模型各有适用场景：挂载可保留 adapter 切换能力并节省复制完整权重的空间，但要求 runtime 支持；merge 后更接近一个完整模型包，但会生成新的完整权重并减少动态启停/切换 adapter 的能力。

merge 能力还有方法和配置限制。PEFT 文档指出，并非所有方法或量化设置都支持 merge；merge 后也不能直接依赖 PEFT 的 adapter 操作继续切换、禁用或拆分权重。[PEFT: Merge the weights](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)

因此，merge 后要作为独立候选重新校验文件、架构、行为和目标 runtime，而不是因为输入资产分别通过检查就跳过输出验证。

## 38.10 量化：来源、配置与派生权重

量化通过更低位宽存储权重，有时也量化激活，以降低内存占用；精度、速度和准确率之间的取舍会随算法、硬件和实现而变化。还要区分两种资产路径：加载全精度权重时由 runtime 即时量化，和仓库中已经存储一份预量化 checkpoint。Transformers 文档分别介绍了这两类加载方式。[Transformers quantization overview](https://huggingface.co/docs/transformers/quantization/overview)

预量化产物应作为来源明确的派生修订登记，至少记录：

- 输入模型的精确版本与权重 digest；
- 量化算法/格式、位宽、粒度和必要参数；
- 校准数据或校准策略（若使用）；
- 量化工具、库和版本；
- 输出文件 manifest 与完整性校验；
- 目标 runtime、硬件要求和评估报告。

性能与质量比较要使用同一模型任务、同一评估数据、相近硬件和 runtime 条件，并分别报告内存、首 token/生成延迟、吞吐或准确率等目标指标。只看到“4-bit”或文件变小，不能推断目标负载一定更快；只看到一个 benchmark 的质量接近，也不能推断所有能力切片都没有退化。

## 38.11 Runtime 兼容性矩阵

兼容性不是 `supports_vllm = true` 这样一个永久布尔值。它至少依赖下列组合：

| 维度 | 需要核对的内容 |
| --- | --- |
| 模型实现 | 架构是否被目标 runtime 原生支持，或通过框架 backend 加载 |
| 文件格式 | shard/index、tensor layout 和加载器是否匹配 |
| Tokenizer/processor | 模板、多模态 processor 和 stop token 是否按预期加载 |
| Adapter/量化 | 对应方法、格式、目标模块与 runtime 版本是否支持 |
| 设备环境 | GPU/加速器架构、驱动、CUDA 或其他依赖版本 |
| 执行模式 | tensor/pipeline/expert parallel 等所需方式是否可用 |

vLLM 的公开模型列表和量化兼容表会随着软件版本、模型实现和硬件支持变化，文档也明确提示兼容矩阵会变化。因此仓库记录时应同时标注证据类型：文档声明、元数据推断、目标环境加载通过、功能 smoke 通过或性能 benchmark 完成。加载通过只证明某种加载路径工作，不代表吞吐或输出质量达标。[vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models/)、[vLLM quantization](https://docs.vllm.ai/en/stable/features/quantization/)

对需要自定义模型代码的路径，还要将代码 revision 和执行权限纳入核验。目标环境检查最好使用和生产相同的 runtime 版本及设备类型；若环境不同，结果应标成部分证据，而不能无条件外推。

## 38.12 训练、评估与部署血缘

模型血缘（model lineage）记录一个修订从哪些输入资产和过程产生。例如：

```text
dataset release + base model
        -> training run
        -> checkpoint
        -> adapter
        -> merge run
        -> merged model revision
        -> quantization run
        -> quantized model revision
        -> evaluation record
        -> deployment reference
```

有些路径不会经过 adapter 或量化；图中的节点表示可能出现的产物关系，并非每个模型都必须包含全部步骤。

训练平台需要把 checkpoint 注册到一个候选版本，并附上训练 run、数据版本和代码/配置关联；评估平台要对精确模型修订运行并回写报告；仓库保存模型派生关系和验证状态；推理平台部署时保存实际解析的 ModelVersion。第 37 章负责 dataset identity 和上游数据血缘；第 40 章负责参数、环境和实验 run 的深入记录；这里将它们作为模型版本的外部关联，不重复实现。

## 38.13 Model Card、机器元数据和评估报告

Model Card 适合向使用者解释模型的用途、限制、训练信息、数据和评估摘要。Hugging Face Hub 将 Model Card 放在模型仓库 README 中，并允许附加任务、许可证、训练数据等 metadata；这便于发现和理解模型，但文字说明不能替代可机器校验的 manifest、审批状态或权限策略。[Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards)

仓库可以同时提供三种信息：

1. **机器元数据**：模型 ID、修订、架构、artifact digest、tokenizer/config 绑定、许可证、依赖和状态。
2. **Model Card**：目标用途、局限、训练与评估说明、已知风险和联系信息。
3. **评估记录**：测试的精确修订、评估集/版本、代码和 runtime、配置、指标及失败样本指针。

评估分数需要能追溯到被评估的确切模型修订。若评估后又改了 tokenizer、权重、模板或量化格式，旧报告不能自动视为新包的评估证据。评估计划和指标定义由第 41 章负责。

## 38.14 权限、许可与安全审核

模型仓库中的权限不是一种开关。至少要区分：

- 谁能查看模型元数据和受限报告；
- 谁能下载权重或源码；
- 谁能在某个环境创建部署；
- 哪些租户/项目可以调用模型；
- 谁能修改 alias、状态或删除版本；
- 是否允许导出、复制到其他区域或公开分享。

第三方模型的许可证和使用条件也需要随来源保留。Model Card 中显示的许可证字段是重要索引，但是否适用于组织的具体用途，仍需由组织的审核流程判断。

安全审核可包括文件完整性、pickle/可执行内容扫描、配置审查、自定义代码审查、依赖来源、权限和密钥检查。Safetensors 可以减少 pickle 权重反序列化执行代码的风险，但模型包里仍可能有自定义 Python 代码或外部依赖；只换一种权重格式不能替代整体供应链审核。

## 38.15 版本状态、别名与回滚

候选模型可能经历注册、校验、评估、可部署、已部署、弃用等状态。具体名字和转换规则由平台定义，不是所有仓库必须采用的固定状态机。关键是每次状态变化有允许的操作者、前置证据和审计记录。

alias 适合作为环境或用途的当前指针，例如 `staging`、`production` 或 `champion`；它可以被重新指向，因此部署记录还要固定解析到的 ModelVersion。MLflow 文档以 alias 和 tag 管理版本引用，并说明 alias 可独立更新；这类灵活性方便发布，却也要求服务启动记录具体版本。[MLflow Model Registry workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow)

回滚本质上是将流量或部署引用切回一个已经验证、仍然可读的旧修订。仓库要确保旧 bundle 的文件和兼容记录仍在；灰度比例、流量切换和回滚触发条件由第 34 章处理。

## 38.16 生命周期和删除保护

模型文件通常很大，训练也会产生多个中间 checkpoint。生命周期策略要考虑候选评估、线上依赖、回滚窗口、再现要求、合规审计和存储成本。

删除候选资产前，应查询：

1. 是否有训练或转换任务把它作为输入；
2. 是否被其他 adapter、merge 或量化产物引用；
3. 是否有评估报告、部署或回滚记录依赖它；
4. 是否有审计、授权或保留要求；
5. 是否有缓存或副本仍被服务引用。

元数据、文件和别名的生命周期可以不同。删除文件前要先解除或迁移部署引用；归档版本可以保留 manifest、digest、评估记录和来源证据，但这些记录不能让已删除的权重被误认为仍可加载。

## 38.17 仓库与训练、评估、推理平台接口

三个主要消费者对仓库的要求不同：

| 消费者 | 写入/读取关系 | 关键接口契约 |
| --- | --- | --- |
| 训练平台 | 写入 checkpoint 或 adapter 候选，并读取 base model | 关联训练 run、数据版本、权重 manifest、tokenizer/config 和精确 base revision |
| 评估平台 | 读取候选修订，写回报告 | 报告固定 model digest、tokenizer、评估数据版本、runtime 和配置 |
| 推理平台 | 解析目标修订并加载 bundle | alias 解析结果、权限、runtime 兼容证据、文件校验和加载状态 |

仓库不需要知道每个消费者的所有内部实现，但要提供稳定的版本解析、只读下载、组件关系、状态和校验结果。消费者应当在自己的记录中保存解析出的修订，而不是仅保留一个随后会变化的名字。

## 38.18 贯穿案例：候选模型到可部署修订

下面是教学情境，不表示特定公司或 runtime 的实测结论。团队在一个基础模型上训练出 LoRA adapter，然后需要为推理服务生成候选模型：

1. 训练平台将 `foundation:rev-17` 和 `support-lora:rev-4` 登记为独立资产；adapter 记录精确 base revision、训练任务、数据版本和目标模块。
2. 仓库根据服务方案决定使用动态 adapter 或 merge。若 merge，则登记新的 `support-chat:rev-1`，保留 merge run 和两个输入资产的关系。
3. 团队为目标设备生成一个量化版本。仓库记录来源修订、工具与格式参数、输出 manifest 和 checksum；它不沿用全精度版本的 ModelVersion。
4. 验证流程检查文件完整、tokenizer/template/config 绑定、许可证和安全策略；对实际 runtime 做加载与请求格式 smoke。
5. 评估平台对准确的候选 digest 运行质量与服务评估，报告回链到模型版本、评估数据和 runtime。
6. 审核通过后，`production` alias 指向具体 ModelVersion；部署记录保存 alias 解析结果和实际加载状态。

```mermaid
flowchart LR
    B["Base Model revision"] --> A["Adapter revision"]
    B --> G["Merge run"]
    A --> G
    G --> Q["Quantized revision"]
    Q --> C["Bundle and runtime checks"]
    C --> E["Evaluation record"]
    E --> R["Release alias"]
    R --> D["Deployment pins ModelVersion"]
```

图中的 alias 是指向版本的入口，不是新的模型内容；deployment 最终 pin 住具体版本。若目标 runtime smoke 失败，候选不能因为文件已注册就标成可部署；若量化质量变化无法解释，则应回到来源模型和转换配置继续排查。

## 38.19 面试讨论的判断顺序

设计模型仓库时，可以按这条顺序展开：

1. 明确模型资产类型和消费者：完整模型、adapter、embedding、reranker 或多模态模型？
2. 设计逻辑模型、不可变版本、bundle manifest 和可变 alias 的身份边界。
3. 说明如何绑定权重分片、tokenizer、config、模板和自定义代码，并校验完整性。
4. 画清 checkpoint、adapter、merge、量化和评估结果之间的 lineage。
5. 针对目标 runtime 和硬件设计兼容矩阵，区分文档声明、加载验证、功能 smoke 和 benchmark。
6. 设计权限、许可证与安全审核，以及 alias 变更和审计策略。
7. 说明训练/评估/推理平台如何通过仓库交换精确模型版本，并讨论缓存、复制和生命周期成本。

常见追问包括：为什么 `main` 或 `latest` 不能复现？只有 safetensors 是否安全？LoRA adapter 怎样确定 base revision？merge 后还能否动态切换 adapter？同一个量化格式为何在两种 GPU/runtime 上结果不同？评估通过后替换 tokenizer 是否还算同一版本？回答时要明确需要哪些证据，以及证据无法覆盖的范围。

## 38.20 常见误区

1. **把对象存储目录叫模型仓库。** 路径不会自动提供模型版本、配套组件关系、权限和发布状态。
2. **把 alias 当成固定版本。** alias 会移动；训练和部署记录需要写下解析后的具体 ModelVersion。
3. **只校验权重，不绑定 tokenizer/config/template。** 模型能够加载不等于它仍按原协议处理输入。
4. **认为 safetensors 保证整个 bundle 安全。** 远程代码、依赖、配置、来源和权限仍需检查。
5. **把 adapter 当作完整模型。** 它依赖特定 base revision 和架构约束。
6. **认为 merge 一定可逆或所有 adapter 都能 merge。** merge 会改变资产形态，并可能丢失动态 adapter 能力；方法支持也有限制。
7. **用“支持某量化格式”推断性能。** 兼容性和收益依赖软件版本、硬件、模型实现、负载及评估口径。
8. **把 model card 的声明当作机器准入证据。** 描述信息、授权判断和 runtime 验证是不同责任。

## 38.21 练习

1. 为一个多文件模型设计 manifest，写出能固定模型修订、校验文件、绑定 tokenizer/config 和定位来源的字段。
2. 一条 `production` alias 改指新版本后，旧服务仍在跑。设计部署记录，使值班人员能判断每个实例实际加载的修订。
3. 一个 adapter 配置只写了 base model 仓库名，没有 revision。列出可能出现的不一致，并补充兼容检查。
4. 对比动态加载 adapter 和 merge 后模型，分别画出仓库资产关系，并说明各自部署约束。
5. 为量化版本设计同条件评估记录；指出哪些指标可比较，哪些结果需要标成环境特定。
6. 某模型需要 `trust_remote_code`，且仓库使用 pickle 权重。写出在模型注册、代码审核、文件校验和目标 runtime 验证中的检查步骤。

## 38.22 本章小结

本章讲了模型仓库如何把模型资产变成可以被安全引用和部署的修订：

1. Model 是逻辑系列，ModelVersion 是固定修订，alias 是可移动的命名引用。
2. 模型 bundle 要绑定权重、索引、tokenizer、config、模板及其他实际需要的组件，并保存可校验的文件清单。
3. Safetensors 可减少 pickle 权重反序列化风险，但不能替代来源、代码、依赖和权限审查。
4. Adapter 依赖 base revision；merge 和量化都会产生新的派生模型资产，必须记录来源并独立验证。
5. Runtime 兼容性取决于模型实现、文件、量化、设备和软件版本，文档支持不能替代目标环境检查。
6. 评估、权限、发布状态和生命周期都应关联具体模型修订；部署记录保存 alias 的最终解析结果。

下一章讨论更广义的 Artifact 管理，覆盖 dataset、checkpoint、eval report 和 deployment package。

## 本章面试题

**Q1：模型仓库要管理哪些对象与版本？**
回答要点：模型权重/checkpoint/revision、架构/配置/tokenizer/模板、adapter/LoRA/量化/校准、推理引擎/部署 manifest、许可/来源/评估/签名/hash、依赖/训练数据/血缘、访问/发布状态；版本不可变/可追溯/可回滚。

**Q2：权重、tokenizer、配置、adapter、量化版本为什么必须一起管？**
回答要点：接口/词表/模板/位置/参数/精度/量化/adapter 组合决定行为与兼容；只换权重或只换 tokenizer/模板会错位/乱码/质量下降/格式失败；量化/adapter 依赖基座版本/训练配置。需 manifest/校验/依赖/加载测试/回滚。

**Q3：checkpoint 与可发布模型制品有什么区别？**
回答要点：Checkpoint 面向训练恢复，含优化器/step/数据/RNG/并行分片，可能巨大/内部/未验收；发布模型是推理/部署用权重/格式/tokenizer/配置/许可/评估/签名，精简/安全/版本化。不能把训练 checkpoint 直接当可发布模型。

**Q4：模型仓库与模型注册/发布系统如何衔接？**
回答要点：仓库管存储/版本/元数据/权限/hash/下载；模型注册/发布管评审/评估门槛/approval/阶段（实验→候选→生产→退役）/路由/部署/回滚/兼容/通知；发布引用不可变模型版本/评估证据/内容/许可，仓库不自动等于可上线。

**Q5：Adapter/LoRA 与基座模型版本如何管理？**
回答要点：记录基座 ID/revision/结构/tokenizer/量化、adapter 权重/训练配置/数据/目标模块/合并方式、兼容范围/评估/许可；部署需加载/合并/回滚/版本对应，基座升级/量化/接口变化可能破坏 adapter；共享/多租户加载隔离。

**Q6：量化版本与校准/评估要记录什么？**
回答要点：精度/方案（INT8/INT4/FP8/NF4/AWQ/GPTQ/GGUF）、校准数据/算法/组大小/尺度、基座/来源、引擎/kernel/硬件支持、质量/延迟/显存/安全评估、回滚；不同量化版本/硬件结果不同，不可只写“4bit”。

**Q7：模型仓库的权限/安全与供应链怎样做？**
回答要点：访问/RBAC/租户/项目、上传/下载/发布/删除审批、签名/校验和/来源/许可、恶意模型/序列化/pickle/代码/依赖风险、加密/密钥、审计/保留；防止模型/权重投毒/后门/未授权下载/镜像/配置篡改。

**Q8：模型版本发布/回滚/退役的治理策略？**
回答要点：版本状态/阶段/兼容/依赖/许可/评估证据/审批/灰度/监控；回滚窗口/旧版本保留/弃用通知/迁移/接口/数据、缓存/会话/产物；退役清理/归档/删除/审计；防止仍依赖的下游断供。

**Q9：模型下载/加载性能/可复现怎么保证？**
回答要点：分片/并行/缓存/边下边校验/摘要/带宽/存储延迟/加载越界；固定源/revision/hash/许可和镜像/环境，离线/私有仓库/备份，避免链接漂移/断网失败；记录下载/加载/耗时/失败。

**Q10：面试中怎样设计模型仓库与发布系统？**
回答要点：先对象/规模/用户/租户/许可/合规/发布流程→存储/元数据/版本/权限/校验/缓存→模型/adapter/tokenizer/配置/量化 manifest→注册/评估/审批/灰度/部署/回滚/退役→安全/审计/监控→与推理平台/实验平台/训练平台接口和边界。
