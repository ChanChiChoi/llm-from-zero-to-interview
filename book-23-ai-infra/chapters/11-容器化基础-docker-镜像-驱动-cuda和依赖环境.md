# 第 11 章 容器化基础：Docker、镜像、驱动、CUDA 和依赖环境

前面几章讲了 GPU、网络、存储和 checkpoint。现在把视线放到任务运行时的环境：代码依赖哪些库，容器怎样访问 GPU，换一台机器后为什么有时就跑不起来？

一个常见场景是：同一个训练镜像在开发机能启动，在集群节点上却报 CUDA 初始化错误。镜像看起来完全相同，问题仍可能来自宿主机驱动、GPU 型号、容器运行时配置、被挂载进来的驱动库，或集群注入的环境变量。镜像固定了重要的一部分，却没有把整台机器一起打包。

理解容器化，先记住这个边界：

> 镜像封装用户态程序和依赖；运行时把镜像变成容器进程，并按配置提供设备、挂载和资源。GPU 驱动、内核、数据和调度条件仍在镜像之外。

## 11.0 本章目标与范围

读完本章，你应该能够：

1. 解释镜像、容器、仓库和容器运行时之间的关系。
2. 说清 GPU 容器里的 CUDA 用户态与宿主机驱动分别由谁提供。
3. 根据 CUDA、驱动、GPU 和框架的支持边界判断兼容性，而不是只比较版本字符串。
4. 设计便于更新、排障和复现的镜像构建方式。
5. 从宿主机、容器运行时、框架与通信层逐步排查环境故障。

本章讲 Docker 镜像、GPU 容器运行时、依赖管理、镜像供应链和环境记录。Kubernetes 如何分配 GPU 留给下一章；NCCL 如何选择网卡和 RDMA 路径留给网络章节。本章的事实依据和版本边界记录在[研究说明](../../research/book23-container-environments-2026-12-02.md)。

## 11.1 镜像、容器、仓库与运行时

先把几个容易混淆的对象分开。

- **镜像（image）**是启动应用所需的文件系统内容、默认配置和启动信息。它通常包含基础系统文件、语言运行时、框架、用户态库和应用文件。
- **容器（container）**是运行时根据镜像创建的隔离进程环境。容器有自己的进程视图、文件系统视图、网络配置和资源限制。
- **镜像仓库（registry）**存放和分发镜像。
- **容器运行时**负责拉取镜像、创建容器、配置隔离和挂载，并启动容器内进程。Docker Engine 是一种常见组合，集群也可能由 containerd 等组件负责运行容器。

镜像和容器的关系可以先记成：

```text
镜像仓库 --拉取--> 镜像（只读的基础内容）
                         |
                    容器运行时
                         |
                         v
容器进程 = 镜像内容 + 可写层 + 挂载 + 运行时配置
```

容器不是一台小型虚拟机。Linux 容器共享宿主机内核，利用命名空间、cgroups 和文件系统隔离等机制限制进程能看到和能使用的资源。虚拟机则会启动自己的内核。共享内核让容器更轻便，也意味着容器隔离依赖宿主机内核和配置，不能把它当成绝对安全边界。[Docker 对容器与虚拟机的说明](https://docs.docker.com/learn/content/what-is-a-container/)对这一差异有直观介绍。

容器化能减少“机器 A 装了某个库、机器 B 没装”的环境漂移，但它只固定镜像中的内容。宿主机内核、GPU 驱动、运行时设备配置、外部数据和启动参数仍可能不同。因此，“使用了容器”是环境管理的起点，不是复现已经完成的证明。

## 11.2 镜像层、可写层和持久数据

Docker 镜像由多层只读内容组成。多个镜像可以共享相同的基础层，容器启动时再叠加一个可写层。容器运行时看到的是合并后的文件系统；在常见实现中，容器对镜像内文件的修改写到可写层，不会反向修改镜像。[Docker 的镜像层与缓存说明](https://docs.docker.com/learn/content/how-image-layers-and-the-build-cache-work/)展示了这一过程。

这会带来一个实际后果：如果程序把日志、模型权重或临时结果写入容器可写层，容器删除或重建后，这些文件可能随之消失。需要跨容器生命周期保留的数据，应放在单独的卷、绑定挂载或外部存储中，再通过挂载交给容器。

可以按生命周期区分：

| 内容 | 通常放在哪里 | 主要原因 |
| --- | --- | --- |
| Python、框架和系统库 | 镜像 | 随镜像版本发布和回滚 |
| 训练或推理代码 | 镜像或只读代码挂载 | 由部署方式和更新频率决定 |
| 数据集、模型权重、checkpoint | 独立存储，再挂载给容器 | 生命周期、体积和访问权限通常独立于镜像 |
| 临时缓存、进程中间文件 | 容器可写层或临时卷 | 允许随容器生命周期清理 |
| 密钥和令牌 | 运行时的秘密管理机制 | 不应烘焙进镜像 |

镜像引用还需要区分 **tag** 和 **digest**。Tag 是可读名称，例如 `trainer:stable`；仓库可以把同一个 tag 更新到另一份内容。Digest 是针对镜像内容对象计算的摘要，用 digest 记录才能明确指定本次使用的镜像内容。Tag 适合日常发布和人类阅读，实验记录、生产部署和回滚通常还要保存解析后的 digest。固定 digest 也意味着需要主动安排安全更新，不能长期停在已经过时的基础镜像上。[Docker 构建最佳实践](https://docs.docker.com/build/building/best-practices/)说明了 pin 基础镜像 digest 的好处及其更新成本。

## 11.3 构建镜像：缓存、上下文和多阶段构建

Dockerfile 描述如何从基础镜像逐步生成镜像。构建时，Docker 可以复用输入没有变化的已有层；某一步的输入发生变化后，该步及依赖它的后续步骤可能需要重新执行。于是，指令顺序会影响重复构建的工作量。

例如，项目代码经常变化，依赖清单却相对稳定。把依赖安装放在代码复制之前，通常能让代码改动复用依赖安装层：

```dockerfile
FROM python:3.12-slim
WORKDIR /app

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
CMD ["python", "-m", "src.train"]
```

这段只展示构建顺序，不是 GPU 镜像配方。真实项目要选用与框架和 CUDA 依赖相符的基础镜像。锁文件若包含哈希，还可以要求安装工具校验实际下载的包；但锁 Python 包并不会自动锁定操作系统仓库、编译器、基础镜像和构建工具。

构建上下文是发送给构建器的文件集合。上下文里混入 `.git`、本地数据、缓存、checkpoint 或凭据，会增加传输和误打包的风险。使用 `.dockerignore` 排除不需要参与构建的内容；训练数据和凭据一般应通过运行时挂载或秘密机制提供，而不是因为“本地目录里刚好有”就进入构建上下文。[Docker 构建最佳实践](https://docs.docker.com/build/building/best-practices/)也建议用 `.dockerignore` 排除无关文件。

多阶段构建可以把编译阶段和最终运行阶段分开。例如，编译原生扩展时需要编译器和头文件，最终镜像可能只需要编译产物与运行时库。这样能减少最终镜像携带的构建工具，但需要确保复制了所有运行所需的共享库和资源，并且构建阶段与运行阶段的 ABI、系统库和 CUDA 目标匹配。多阶段不是“越多越好”：如果运行时缺少动态库，镜像虽然变小，程序仍会在启动时失败。

缓存和镜像体积的实际收益受仓库、网络、节点本地缓存和解压性能影响。没有同一环境下的测量，就不应把某个镜像大小、缓存命中率或冷启动时间当成通用标准。

## 11.4 依赖锁定不等于版本号相同

AI 环境的依赖不止是 Python 包。它还可能包含：

- Python 解释器和 wheel 的平台标签；
- PyTorch 或 TensorFlow 及其编译选项；
- CUDA Runtime、cuDNN、cuBLAS 等用户态库；
- NCCL 等分布式通信库；
- 编译器、C++ 标准库和系统共享库；
- Triton、FlashAttention 或项目自己的 CUDA/C++ 扩展；
- serving runtime 及其插件。

纯 Python 包通常更少受本机 ABI 影响。带有 C/C++/CUDA 扩展的 wheel 则依赖 Python ABI、框架接口、编译器 ABI、系统库和目标 GPU 架构。把一个扩展从某个环境复制到另一环境，包名和版本一样，也可能因缺少共享库或 ABI 不一致而加载失败。PyTorch 的[自定义 C++/CUDA 扩展文档](https://docs.pytorch.org/docs/stable/cpp_extension.html)明确涉及编译器、CUDA 工具链和 ABI 兼容检查。

依赖锁定应尽可能覆盖包版本和构建产物身份。对私有 wheel、内部源和自行编译的扩展，还要保存来源、构建参数和产物哈希。若构建时依赖会变化的系统包仓库，即使 Python 锁文件没变，重新构建也未必得到完全相同的镜像；因此需要同时记录基础镜像和构建输入。

检查某个框架组合时，先查框架和 CUDA 发行包的官方支持方式，再验证目标机器。不要要求所有组件的版本号字符串彼此完全相同；也不要仅凭版本数字接近就认定兼容。框架发行包可能携带或依赖特定 CUDA 用户态库，容器中的另一个 Toolkit 不一定是框架运行时实际使用的那套库。

## 11.5 GPU 容器怎样访问设备

GPU 容器不是把驱动完整复制进镜像后独立运行。常见 Linux 部署中，宿主机安装 NVIDIA GPU 驱动；容器运行时再按配置将需要的 GPU 设备和驱动组件暴露给容器。NVIDIA Container Toolkit 为 Docker、containerd 等容器引擎提供 GPU 容器集成；它支持传统的 runtime 配置，也支持 CDI 等设备描述方式。实际采用哪条路径，取决于运行时、版本和集群配置。[安装指南](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)、[CDI 支持说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

可以把边界画成这样：

```text
宿主机
├── Linux 内核
├── NVIDIA 内核驱动与 GPU 设备
├── 容器引擎及 NVIDIA Container Toolkit
└── 容器
    ├── 应用与深度学习框架
    ├── CUDA 用户态库
    └── 运行时按配置暴露的 GPU 设备与驱动用户态组件
```

驱动能力配置会影响容器获得哪些驱动库和程序。NVIDIA 文档将 `compute` 用于 CUDA 计算能力，将 `utility` 用于 NVML 和 `nvidia-smi` 等管理能力；因此容器内 `nvidia-smi` 不可用，不一定等价于 CUDA 计算路径完全不可用，反过来，能运行 `nvidia-smi` 也不证明框架中的 CUDA kernel 一定可执行。[NVIDIA Container Toolkit 的 Docker 专项配置](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)列出了驱动能力和设备配置。

GPU 是否“分配给这个任务”又是一个独立问题。单机运行时可能显式选择 GPU；集群则由更上层的调度与设备管理组件完成分配。本章只关注设备最终有没有进入容器，不展开下一章的调度机制。

## 11.6 驱动与 CUDA：先分清版本属于哪一层

日常交流中，“CUDA 版本”可能指不同对象：

1. **NVIDIA Driver**：宿主机驱动，包含与 GPU 和内核交互的组件。
2. **CUDA Driver API**：应用通过它请求设备、上下文和执行能力。
3. **CUDA Runtime**：应用运行时使用的一组 CUDA 用户态接口和库。
4. **CUDA Toolkit**：开发工具和库的集合，包含 `nvcc` 等组件；运行预编译程序不一定需要在宿主机另装完整 Toolkit。
5. **框架配套 CUDA 库**：框架发行包使用的 CUDA 相关用户态依赖，具体内容随发行方式而异。

容器里的框架或应用通常使用镜像中的 CUDA 用户态库；宿主机提供驱动侧能力。NVIDIA 的兼容性指南区分了不同升级路径，不能将它们简化为“容器 CUDA 版本必须和宿主机 CUDA Toolkit 版本相等”。

通常，新驱动能够向后运行使用较旧 CUDA 用户态构建的应用。反方向则需要更仔细判断：较新的 CUDA Toolkit 构建出来的应用能否在旧驱动上运行，取决于适用的兼容机制、最低驱动要求、应用使用的特性、GPU 和平台。

CUDA 11 起提供同一大版本族内的小版本兼容，但它有条件。例如，应用如果依赖较新驱动提供的功能，旧驱动可能返回“需要更新驱动”一类错误；使用 PTX 的程序在旧驱动上的兼容也可能受限。跨 CUDA 大版本的 forward compatibility 则使用额外兼容包，并且仅适用于文档列明的平台和 GPU。精确判断时，要查目标 Toolkit 版本的 Release Notes 和 [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)，并针对实际程序验证。[小版本兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)与[Forward Compatibility 说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)描述了各自的支持条件和限制。

还有一个常见误区：`nvidia-smi` 输出中的 `CUDA Version`（当前文档称 CUDA UMD Version）说明驱动支持的最新 CUDA 版本，通常但不总是等于机器安装的 CUDA Toolkit 版本。它不是“容器里装了哪个 Toolkit”的检测命令。要了解框架包和 Toolkit 的实际来源，应分别检查包管理信息、安装路径、框架构建信息和动态库加载情况。[NVIDIA 对该字段的定义](https://docs.nvidia.com/deploy/nvidia-smi/index.html)明确说明了这一点。

## 11.7 框架、原生扩展与逐层验证

CUDA 驱动兼容只是环境检查的一部分。即使容器能枚举 GPU，后续仍可能在框架初始化、cuDNN/cuBLAS 调用、扩展导入或多卡通信时失败。

可以按从浅到深的顺序验证：

1. 容器进程能否看到被分配的设备。
2. 框架能否初始化 CUDA。
3. 一个简单 GPU 运算能否完成并同步。
4. 需要的原生扩展能否导入并执行。
5. 多 GPU 或多节点通信能否在目标网络路径上运行。
6. 实际训练或推理入口能否加载模型、数据并完成预期工作。

例如，下列 PyTorch 片段检查 CUDA 是否可用，并执行一次张量运算：

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    x = torch.randn((512, 512), device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("device:", torch.cuda.get_device_name(0))
    print("result shape:", tuple(y.shape))
```

`torch.cuda.is_available()`返回的是当前 CUDA 是否可用的布尔值。[PyTorch API 文档](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html)并没有把它定义成完整训练环境验收；所以即使它返回 `True`，也还不能证明目标扩展 ABI 正确、显存足以容纳真实模型、NCCL/RDMA 路径可用或任务可以稳定运行。

自定义扩展失败时，重点查清它是在哪个环境编译的：PyTorch 版本和构建、CUDA Toolkit、编译器、C++ ABI、目标 GPU 架构，以及实际缺少的动态库。先在目标基础镜像中重新构建扩展，比把未知环境里的二进制文件复制进来更容易追踪。分布式验证则需要多个设备和目标网络环境；单卡矩阵乘法不会替代 NCCL 或多节点通信验证。

## 11.8 训练镜像和推理镜像按任务设计

训练和推理共享很多底层依赖，但运行职责不同。训练可能需要编译工具、数据处理包、分布式训练库、实验追踪组件和调试工具；推理服务可能需要 serving runtime、模型加载组件和面向部署的启动程序。两者可以从同一个已验证基础镜像派生，也可以独立构建。应根据依赖、更新节奏、攻击面和回滚需求作决定，而不是把“必须完全分离”当成硬规则。

模型权重通常独立于镜像发布。这样可以分别更新程序环境和模型版本，也避免把大型权重复制到每个镜像版本中。具体是否预置权重取决于交付与网络条件，但需要把镜像、权重和配置作为不同的版本化对象记录。

优化镜像时也要看任务路径：编译器是否只在构建时需要，调试工具是否可放在开发镜像，模型文件是否应来自模型仓库，节点是否能预拉取常用层。删掉某个依赖前，先确认它不是入口脚本、动态链接或运行时编译所需。

## 11.9 镜像供应链与运行安全

镜像治理不只是“扫描一次然后推送”。平台通常需要回答：基础镜像来自哪里、实际部署的是哪个 digest、依赖有哪些、由什么构建流程产生、漏洞如何跟进、谁可以推送和拉取。

可组合的控制包括：

- 使用可信的基础镜像来源，记录基础镜像 digest，并制定定期更新流程。
- 构建时生成 SBOM 和 provenance，分别描述镜像软件组成与构建过程。[Docker Build attestations 文档](https://docs.docker.com/build/metadata/attestations/)介绍了这两类材料。
- 对镜像进行漏洞扫描，并根据漏洞是否可达、影响版本和业务风险制定修复或例外流程。
- 如需使用镜像签名，应在部署处配置对应信任策略；有签名不代表镜像自动安全。
- 限制 registry 的推送、覆盖和读取权限，并保留必要审计信息。

构建时需要私有仓库凭据时，不要把密码写入 Dockerfile 的 `ARG` 或 `ENV`。它们可能进入镜像元数据、构建记录或后续容器环境。Docker BuildKit 支持在构建指令执行期间挂载秘密，例如：

```dockerfile
# syntax=docker/dockerfile:1
RUN --mount=type=secret,id=package_token \
    install-private-dependencies --token-file /run/secrets/package_token
```

凭据由构建命令通过 secret mount 提供，而不是写入镜像文件系统。[Docker Build secrets](https://docs.docker.com/build/building/secrets/)说明了 secret mount 的用法。构建脚本仍可能把秘密打印到日志或复制到产物里，因此秘密挂载也要求控制脚本和日志访问。

运行时应遵循最小权限原则。`privileged` 模式、宽泛的宿主机目录挂载、过多 Linux capability 或可写系统目录都会扩大影响范围。能以非 root 用户运行时应评估非 root；能只读挂载的文件系统应避免不必要的写权限。GPU 设备访问本身需要运行时授予相应能力，不能因此默认给整个容器开放所有主机权限。

## 11.10 记录一次任务实际运行的环境

镜像 digest 是必要的环境身份信息，却不是完整的复现记录。同一镜像在不同宿主机上运行，可能面对不同的驱动、GPU 架构、运行时配置、挂载数据或环境变量。

一次任务至少应能追溯：

| 类别 | 建议记录的内容 |
| --- | --- |
| 镜像 | registry 引用、digest、平台架构、基础镜像与构建 provenance |
| 主机 | 驱动版本、GPU 型号与架构；集群环境记录实际分配到的设备 |
| 容器运行时 | 引擎/运行时版本、设备暴露方式、可见 GPU 与必要的驱动能力 |
| 软件栈 | Python、框架、CUDA 用户态相关包、NCCL 和原生扩展版本或哈希 |
| 任务输入 | 代码 commit、配置、数据与模型版本 |
| 启动方式 | 入口命令、资源请求、关键非秘密环境配置与挂载路径 |

示意记录可以是：

```yaml
image:
  reference: registry.example/team/train
  digest: sha256:<镜像内容摘要>
  platform: linux/amd64
host:
  driver: <宿主机驱动版本>
  gpu: <型号与架构>
runtime:
  engine: <容器运行时及版本>
  visible_devices: <分配给任务的设备标识>
application:
  framework: <框架发行版本>
  code_commit: <代码提交>
  data_version: <数据版本>
  command: <入口命令>
```

示例中的尖括号内容需要由运行系统填入，不能把真实秘密放到记录里。对敏感配置应记录秘密标识或版本，而非明文。

环境记录提高的是可追溯和重建能力。它不保证不同 GPU、不同内核或不同执行顺序下训练结果逐位相同；逐位复现还涉及算法确定性、数据读取顺序、随机数、分布式通信和硬件实现。

## 11.11 分层排查环境故障

遇到环境故障时，先保存准确错误、镜像 digest、宿主机驱动和任务配置，再沿调用链从外到内检查。不要一开始就通过升级所有包来“试试看”，那会改变多个变量，让根因更难定位。

### 容器里看不到 GPU

1. 先确认宿主机驱动和设备正常。
2. 确认任务确实获得了 GPU 资源；集群里的分配问题由调度与设备管理链路检查。
3. 检查容器引擎是否配置了 NVIDIA Container Toolkit、CDI 或平台采用的设备暴露机制。
4. 检查容器得到的设备标识、权限和 driver capabilities。
5. 分别检查 `nvidia-smi` 与框架的 CUDA 初始化。管理工具不可见和 CUDA 计算不可用是相关但不同的现象。

### `nvidia-smi` 正常，框架 CUDA 初始化失败

检查框架发行包是否包含 CUDA 支持、实际加载的 `libcuda`/CUDA 用户态库、驱动最低要求和容器内动态库路径。不要从 `nvidia-smi` 的 CUDA 字段推断容器已安装 Toolkit，也不要只通过设置 `LD_LIBRARY_PATH` 遮盖库冲突；先确认应该由宿主机注入还是由镜像提供的库被加载。

### 自定义 CUDA 扩展导入失败

查看扩展编译日志和动态链接错误，核对 Python ABI、PyTorch 构建、编译器/C++ ABI、CUDA Toolkit、GPU 架构目标及运行时共享库。必要时在目标镜像里重新编译，再做实际算子调用。能够 `import torch` 不代表第三方 CUDA 扩展已兼容。

### 单卡可用，多卡或多节点失败

先确认单卡 CUDA 运算，再检查 NCCL 版本与初始化信息、容器网络、设备可见性、网卡和 RDMA 设备暴露、GPU 到网卡的路径。通信机制和网络拓扑的具体排查见网络章节；容器镜像只提供软件环境，并不能替代网络和设备配置。

### 本地可运行，集群失败

逐项对比两边的镜像 digest、宿主机驱动、GPU 型号、运行时设备配置、用户身份、挂载路径、环境变量、入口命令和数据版本。不要只对比 tag；tag 相同并不能证明实际镜像内容相同。

## 11.12 面试回答：怎样设计 AI 训练平台的容器环境

回答时可以按“封装什么、依赖什么、怎么验证、怎么复现、怎么更新”组织：

> 容器镜像把应用的用户态文件、框架和依赖做成可分发的运行环境，减少机器之间的环境漂移。GPU 容器仍共享宿主机内核，并依赖宿主机 NVIDIA 驱动和容器运行时暴露 GPU，所以我会把镜像里的 CUDA 用户态、框架和扩展，与宿主机驱动、GPU 架构和设备配置分开管理。
>
> 构建时锁定关键依赖，记录基础镜像和产物 digest，按依赖变更频率安排 Dockerfile 层，使用构建上下文排除规则和适当的多阶段构建。验证不止是镜像能构建：需要检查设备暴露、框架 GPU 运算、关键原生扩展，以及任务实际使用的分布式通信和模型加载。
>
> 部署时记录镜像 digest、驱动、GPU、运行时、框架与原生库、代码和数据版本、命令及关键配置。安全上使用受控的基础镜像和 registry 权限，按策略处理扫描、SBOM、provenance 和签名；凭据通过秘密机制提供，不烘焙进镜像。之后根据安全公告和业务验证更新基础镜像，并保留可回滚的已验证版本。

面试官继续追问时，可以说明：

1. **为什么容器里有 CUDA，仍可能报告驱动不兼容？**
   因为镜像中的 CUDA 用户态要通过宿主机驱动访问 GPU；不同 CUDA 兼容路径有最低驱动和功能限制，需查对应发行说明并验证具体程序。

2. **`nvidia-smi` 显示的 CUDA Version 是什么？**
   它表示驱动支持的 CUDA 版本，不一定等于机器安装的 Toolkit，更不是框架实际加载库的完整证明。

3. **镜像 tag 和 digest 有什么区别？**
   Tag 是可移动的名称；digest 指定镜像内容。复现和回滚应保存实际使用的 digest，并安排 digest 更新以获得安全修复。

4. **为什么一个框架能导入，任务仍可能失败？**
   导入没有覆盖真实 GPU 运算、原生扩展 ABI、显存需求、多卡通信、模型/数据挂载和任务配置。要按调用链验证到目标工作负载。

5. **SBOM 和签名是否意味着镜像安全？**
   SBOM 描述软件组成，provenance 描述构建过程，签名可用于验证发布者或内容身份；它们需要结合信任策略、漏洞处置和运行时隔离使用。

## 11.13 本章小结

1. 镜像是只读环境模板，容器是由运行时创建的进程环境；容器共享宿主机内核。
2. 容器可写层适合临时修改，数据集、权重、checkpoint 和日志要根据生命周期放在独立存储中。
3. GPU 容器依赖宿主机驱动和容器运行时暴露设备；镜像里的 CUDA 用户态不能替代驱动。
4. CUDA 兼容有不同支持路径和例外，`nvidia-smi` 的 CUDA 字段也不等于 Toolkit 安装版本。
5. 版本锁定要覆盖框架、原生扩展、系统库和构建产物；导入成功不等于目标任务可运行。
6. 镜像 digest、依赖锁定、SBOM/provenance、扫描、签名和 registry 权限承担不同职责，需要组合使用。
7. 完整复现记录还应包含宿主机、GPU、运行时、代码、数据、命令和关键配置。
8. 环境排障从宿主机和设备暴露开始，再到库加载、框架、扩展和分布式通信逐层验证。

下一章进入 Kubernetes 与 GPU 资源管理，讨论集群如何发现、分配和调度 GPU。
