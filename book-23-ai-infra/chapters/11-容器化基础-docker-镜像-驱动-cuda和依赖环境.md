# 第 11 章：容器化基础：Docker、镜像、驱动、CUDA 和依赖环境

先从一个常见故障开始：训练代码和容器镜像在开发机上运行正常，提交到集群后却提示找不到 GPU，或在初始化 CUDA 时失败。团队说“镜像是同一个”，问题还是没解决。

原因通常是把容器当成了一台装好的机器。容器镜像封装了应用的用户态文件和依赖；运行容器时，宿主机内核、GPU 驱动、设备分配、挂载和运行参数仍然参与工作。镜像相同能减少一部分差异，却不能保证两次运行的整套环境都相同。

本章就沿着这次故障往下查：先确认运行的镜像是谁，再看 GPU 怎么进入容器、容器中的 CUDA 库怎样连接宿主机驱动，最后验证框架和真实任务。理解这条链，就能解释容器帮了什么忙、没帮什么忙。

## 11.0 本章目标与范围

学完后，你应该能做四件事：

1. 说清镜像、容器、镜像仓库和容器运行时各自负责什么。
2. 沿着“宿主机驱动 → 运行时暴露 GPU → 容器里的 CUDA 与框架”解释 GPU 容器如何启动。
3. 遇到 CUDA 或扩展报错时，按层收集证据，而不是先把所有依赖升级一遍。
4. 记录一次任务真正运行的镜像和主机环境，让团队之后能对照、回滚和复查。

本章聚焦 Docker、GPU 容器运行时、依赖、供应链和复现。Kubernetes 怎样分配 GPU 留给下一章；NCCL 怎样使用网卡和 RDMA 回到网络章节。本章核对的框架版本和资料来源见[研究记录](../../research/book-23-ai-infra/book23-container-environments-2026-12-02.md)。

## 11.1 镜像、容器、仓库与运行时

把一次容器运行拆成四个东西来看：

- **镜像**：应用启动所需的文件和默认配置，例如 Python、框架、用户态库和代码。
- **容器**：容器运行时启动起来的隔离进程。它使用镜像内容，同时可能有自己的可写层、挂载和资源配置。
- **镜像仓库**：存放并分发镜像的服务。
- **容器运行时**：拉取镜像、设置进程隔离和挂载、提供设备，再启动容器内程序的软件。Docker Engine、containerd 等都是常见运行路径中的组件。

可以把它想成“应用包”和“运行现场”的区别：镜像是包，容器是这个包在一台主机上启动后的进程现场。镜像内容相同，启动参数和主机不同，运行现场也可能不同。

Linux 容器不是一台带自己内核的小虚拟机。容器进程共享宿主机内核，再通过命名空间、cgroups 和文件系统隔离等机制限制彼此能看到的进程、资源和文件。共享内核让容器更轻，但也说明容器仍依赖宿主机内核和运行时配置；它本身不是绝对安全边界。[Docker 对容器和虚拟机的说明](https://docs.docker.com/learn/content/what-is-a-container/)介绍了这种区别。

因此，“我们已经容器化了”只表示把一部分用户态环境打包了。它不代表驱动、GPU、网络、数据、密钥和启动配置也一起固定了。

## 11.2 镜像层、可写层和持久数据

Docker 镜像由只读层组成。启动容器后，Docker 在上面再加一个该容器自己的可写层。程序可以像写普通文件一样往容器里写，但这些改动不在原镜像中；容器删掉后，可写层里的数据也会消失。需要长期保存的数据，应放到卷、绑定挂载或外部存储。[Docker 镜像层和可写层说明](https://docs.docker.com/learn/content/how-image-layers-and-the-build-cache-work/)展示了容器删除后数据随可写层一起删除的过程。

先按数据的生命周期安排它们的位置：

| 内容 | 常见位置 | 判断理由 |
|---|---|---|
| Python、框架和系统依赖 | 镜像 | 跟着镜像版本部署和回滚 |
| 训练或推理代码 | 镜像，或受控的只读挂载 | 看代码更新方式和启动要求 |
| 数据集、权重、checkpoint | 独立存储，再挂载给容器 | 生命周期和体积通常与镜像不同 |
| 临时缓存、进程中间文件 | 可写层或临时卷 | 可以随这次容器运行清理 |
| 密钥、访问令牌 | 运行时的 secret 管理机制 | 不应打包进镜像 |

还有两个镜像名称经常混淆：**tag** 是人容易读的名字，仓库可以把它指向新内容；**digest** 是具体内容的摘要。团队说“用了 `train:stable`”还无法确认两次是不是同一份镜像；记录解析后的 digest 才能把内容说清楚。固定 digest 后仍要按安全更新流程升级，不能因为内容固定就长期不修补。[Docker 镜像构建最佳实践](https://docs.docker.com/build/building/best-practices/)说明了基础镜像 digest 的用途和更新取舍。

## 11.3 构建镜像：缓存、上下文和多阶段构建

现在来构建一个训练镜像。Dockerfile 的每条指令都会使用输入并形成构建结果。输入没有变化时，构建器可能复用缓存；某一步的输入变了，它之后依赖这一步的内容也可能需要重做。

训练代码通常比依赖清单更常改。可以先复制锁文件并安装依赖，再复制代码，让单纯改代码时有机会复用依赖安装结果：

```dockerfile
FROM python:3.12-slim
WORKDIR /app

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
CMD ["python", "-m", "src.train"]
```

这只是为了说明构建顺序，不是 GPU 训练的完整镜像配方。实际项目应选择和框架、CUDA 用户态及原生扩展相符的基础镜像。锁定 Python 依赖也没有锁住基础镜像、系统包仓库和编译器；这些输入要另行记录。

**构建上下文**是构建器能读取的一组文件。如果本地目录里有 `.git`、数据集、checkpoint、缓存和凭据，它们可能被不必要地发送给构建器。用 `.dockerignore` 排除不参与构建的内容；不要让训练数据和凭据因为“就在项目目录里”而进入镜像。[Docker 构建最佳实践](https://docs.docker.com/build/building/best-practices/)介绍了 `.dockerignore` 和缓存复用。

需要编译 CUDA 扩展时，可以用多阶段构建把“编译环境”和“最终运行环境”分开：编译阶段安装编译器和头文件，运行阶段只带运行所需产物和库。这样可能减少最终镜像里的构建工具，但两阶段仍要使用兼容的 ABI、系统库和 CUDA 目标；如果漏掉运行库，镜像变小也只是把失败推迟到启动时。

缓存和多阶段构建能否缩短构建或启动时间，受网络、仓库、节点缓存和存储影响。团队应在自己的流水线上测量，不能把某个镜像大小或缓存命中率当成所有环境的固定目标。

## 11.4 依赖锁定不等于版本号相同

训练镜像里的“依赖”不只有 Python 包。实际运行链可能包括：Python 和 wheel、PyTorch 或 TensorFlow、CUDA 用户态库、cuDNN/cuBLAS、NCCL、系统共享库、编译器，以及 Triton、FlashAttention 或项目自定义的 C++/CUDA 扩展。

纯 Python 包通常较少受本机 ABI 影响；带原生代码的包还会依赖 Python ABI、框架接口、C++ ABI、共享库和 GPU 架构。所以，两个环境显示相同包版本，也不保证扩展可以加载。比如扩展在另一个 PyTorch/CUDA 组合中编译，复制到当前镜像后可能报“找不到符号”或缺少动态库。PyTorch 的扩展文档说明了编译器、CUDA Toolkit 和目标架构等构建输入。[PyTorch C++/CUDA 扩展文档](https://docs.pytorch.org/docs/stable/cpp_extension.html)

实际维护时，要把“版本号”扩展为“构建输入和产物身份”：锁文件、包哈希、基础镜像 digest、系统依赖版本，以及私有 wheel 或自编译扩展的来源、构建参数和产物哈希。然后按官方支持矩阵选择框架、CUDA 和驱动组合。

不要要求所有版本号必须相同，也不要因为数字接近就认定兼容。框架发行包可能自带或依赖特定 CUDA 用户态库；容器里另外安装的 CUDA Toolkit 也未必是框架运行时实际加载的那一套。判断时看发行说明、包来源、动态库加载路径和真实算子运行结果。

## 11.5 GPU 容器怎样访问设备

回到开头的故障：集群容器里看不到 GPU。容器镜像不会自己找到主机上的 GPU；宿主机需要安装 NVIDIA 驱动，容器运行时还要按配置把设备和所需驱动组件暴露给容器。

NVIDIA Container Toolkit 为 Docker、containerd 等运行路径提供 GPU 容器集成。某些环境用容器引擎的 NVIDIA runtime 配置，另一些使用 CDI（Container Device Interface）描述要注入的设备。该用哪种方式要看主机运行时和集群实际配置，不能只看 Dockerfile。[NVIDIA Container Toolkit 安装说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) [CDI 支持说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

可以把边界分成三层：

1. **宿主机**提供内核、GPU 设备和安装好的 NVIDIA 驱动。
2. **容器运行时**根据任务配置把 GPU 设备和必要的驱动用户态组件交给容器。
3. **容器镜像**提供框架和它使用的 CUDA 用户态库。

运行时的 driver capabilities 也会影响容器里看得到哪些工具。NVIDIA 文档把 `compute` 用于 CUDA 计算，把 `utility` 用于 NVML 和 `nvidia-smi`。所以，容器里没有 `nvidia-smi` 不一定说明 CUDA 计算完全不可用；反过来，`nvidia-smi` 能显示设备也不等于 PyTorch 的 CUDA 运算一定能成功。[NVIDIA Container Toolkit 驱动能力说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

单机运行时怎样显式选 GPU、集群怎样把 GPU 分给作业，是资源管理问题，下一章会讲。本章只检查 GPU 有没有通过运行时进入容器。

## 11.6 驱动与 CUDA：先分清版本属于哪一层

有人看到 `nvidia-smi` 输出 CUDA 版本后，就说“宿主机装的是这个 Toolkit”。这个判断不可靠，因为日常说的 CUDA 可能指四种东西：

- **NVIDIA 驱动**：宿主机上与 GPU、内核交互的软件。
- **CUDA Driver API**：应用用来请求设备和执行能力的接口。
- **CUDA Runtime**：应用运行时使用的 CUDA 用户态接口和库。
- **CUDA Toolkit**：开发工具和库的集合，包含 `nvcc` 等工具。只运行一个预编译应用时，主机不一定安装了完整 Toolkit。

框架发行包还可能提供自己使用的 CUDA 用户态依赖，因此应把“驱动是什么”和“应用实际加载了哪些库”分开查。

一般来说，新驱动可以运行使用较旧 CUDA 用户态构建的程序。反过来，较新的 CUDA Toolkit 构建的应用能否在旧驱动上运行，要查对应兼容路径。CUDA 11 及以后有同一大版本系列内的小版本兼容，但会受最低驱动、功能特性、PTX 和目标 GPU 等限制；跨大版本的 forward compatibility 需要特定兼容包，并且只支持文档列出的平台和 GPU。具体组合以对应 Toolkit 的 Release Notes 和 [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)为准，不能用一个固定版本号比较式代替。[小版本兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) [Forward Compatibility 说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)

再看 `nvidia-smi`：当前 NVIDIA 文档把旧字段 `CUDA Version` 标为弃用，并使用 **CUDA UMD Version**。它表示驱动支持的最新 CUDA 版本，通常但不一定等于主机安装的 Toolkit 版本。它也不说明容器里的框架实际加载了哪一个 CUDA 库。[NVIDIA `nvidia-smi` 字段说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

排障时不要只比较镜像和主机的 CUDA 数字。先确认它们说的是哪一层，再看目标 Toolkit 的最低驱动要求、实际 GPU 和应用用到的特性。

## 11.7 框架、原生扩展与逐层验证

现在设备已经进入容器，接着验证框架是否真的能用它。按从简单到真实的顺序查：

1. 容器进程能否看到分配的 GPU。
2. 框架是否启用了 CUDA，能否初始化。
3. 一个简单 GPU 运算能否完成并同步。
4. 任务用到的第三方或自定义扩展能否加载并运行。
5. 多 GPU 或多节点通信能否在目标网络环境运行。
6. 真实训练或推理命令能否加载模型、数据并完成一段工作。

下面的 PyTorch 小检查比“能 import torch”多走一步：它把张量放到 GPU，执行运算并同步。CUDA 运算可能异步提交；同步能让这一步的错误更容易在检查时暴露。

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

`torch.cuda.is_available()`只回答当前进程判断 CUDA 是否可用；PyTorch 文档没有把这个布尔值定义成整项训练的验收。[PyTorch API 文档](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html)一个小矩阵能算，也仍不能证明 FlashAttention 等扩展 ABI 正常、真实模型有足够显存、多机 NCCL 通信可用或训练数据挂载正确。

扩展导入失败时，先读错误里的动态库名称和符号，再核对扩展编译使用的 Python、PyTorch、编译器、C++ ABI、CUDA Toolkit 和 GPU 架构。能在目标镜像中重编译时，构建过程和产物来源更容易追踪。验证多卡和多节点时要使用目标设备与网络路径；单卡运算不能替代集合通信测试。

## 11.8 训练镜像和推理镜像按任务设计

训练和推理共享部分框架和 CUDA 依赖，但工作内容可能不同。训练环境可能需要编译器、数据处理库、分布式训练包和调试工具；推理环境可能更关注 serving runtime、模型加载路径和启动稳定性。

不必先定“训练镜像和推理镜像一定分开”或“一定共用”。先列出两类任务的依赖、更新频率和安全要求，再决定从同一个已验证基础镜像派生，还是单独构建。模型权重也通常作为独立版本化产物，通过模型仓库或存储加载，便于单独更新和回滚；是否预置权重要结合交付和网络条件。

删掉编译器或调试工具前，先确认入口脚本和运行时不会调用它们。优化目标是让运行内容和任务需要相符，同时保持镜像可构建、可验证和可更新。

## 11.9 镜像供应链与运行安全

企业交付镜像时，需要回答几个实际问题：基础镜像从哪里来？部署时实际拉取了哪个 digest？镜像里包含哪些软件？谁可以推送？发现漏洞后如何更新？

这些证据各自解决不同问题：

- **Digest**标识具体镜像内容；它本身不说明内容安全。
- **SBOM**列出软件组成；它便于查漏洞，但不会自动修复漏洞。
- **Provenance**记录构建过程和输入；它帮助追溯产物来源，不代替构建可信策略。
- **漏洞扫描**报告已知风险；团队仍要判断适用性、升级路径和例外期限。
- **签名与验证策略**帮助确认部署的镜像符合组织信任规则；只生成签名而不验证，并不会限制集群运行未批准镜像。
- **Registry 权限**控制谁可以发布和拉取，并应配合审计。

构建时需要访问私有包仓库，不能把密码写到 Dockerfile 的 `ARG` 或 `ENV` 中；Docker 文档说明这类变量可能留在最终镜像或元数据中。BuildKit secret mount 可在某一条构建指令执行期间提供凭据，不把它持久化为镜像内容。[Docker Build secrets](https://docs.docker.com/build/building/secrets/)但挂载不会阻止构建命令把密码打印到日志或复制到别处，所以还要审查构建脚本和日志访问。

运行容器也要遵循最小权限。`privileged`、宽泛宿主机目录挂载、额外 Linux capability 和可写系统目录都会扩大容器进程的权限。确有 GPU 设备访问需求，不代表要给容器开放所有主机权限；应按平台方案只授予任务运行所需的设备和能力。

## 11.10 记录一次任务实际运行的环境

假设开发机成功、集群失败。要比较两次运行，不能只看镜像 tag。至少记录以下信息，才能知道还缺哪一层：

| 记录项 | 建议内容 |
|---|---|
| 镜像 | registry 地址、解析后的 digest、平台架构、基础镜像与构建来源 |
| 宿主机 | NVIDIA 驱动、GPU 型号与架构 |
| 容器运行时 | 引擎/运行时版本、GPU 暴露方式、实际可见设备 |
| 软件依赖 | Python、框架、CUDA 用户态库、NCCL 和原生扩展版本或产物哈希 |
| 任务输入 | 代码 commit、模型和数据版本、配置 |
| 启动方式 | 入口命令、关键非秘密环境变量、挂载和资源配置 |

可以把记录写成一次运行的环境清单：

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
  model_version: <模型版本>
  data_version: <数据版本>
  command: <入口命令>
```

尖括号部分由任务系统填入。不要把明文密钥放进环境记录；记录密钥的受控引用或版本标识即可。同一镜像 digest 提高了环境可追溯性，但没有固定宿主机驱动、GPU、挂载、代码参数，也不保证不同环境的训练结果逐位相同。

## 11.11 分层排查环境故障

回到开头的“开发机能跑、集群不能跑”。先保存错误、两次运行的镜像 digest 和主机环境，再按进程实际经过的层往下查。一次只验证一层，避免同时升级驱动、框架和扩展后失去对照。

### 11.11.1 容器里看不到 GPU

先在宿主机确认驱动和 GPU 正常；再确认作业真的获得了 GPU；然后检查容器运行时是否配置了 NVIDIA Container Toolkit 或 CDI，设备和需要的 driver capabilities 是否进入容器。若只有 `nvidia-smi` 不可用，也要分别检查 `utility` 能力与 CUDA 计算所需的 `compute` 能力。

### 11.11.2 `nvidia-smi` 能运行，框架却初始化失败

先查清框架包来自哪个安装渠道，以及进程实际加载了哪些 CUDA 用户态库和 `libcuda`。然后按 CUDA Compatibility Guide 核对驱动要求、GPU 和应用特性。不要把 `nvidia-smi` 输出的 CUDA UMD Version 当成容器中 Toolkit 的安装证明，也不要先通过改 `LD_LIBRARY_PATH` 遮住库冲突。

### 11.11.3 框架能用，原生扩展加载失败

看报错具体缺哪个动态库或符号，再检查扩展编译时的框架、Python ABI、编译器、C++ ABI、CUDA Toolkit 和 GPU 架构设置。可以在实际部署用的基础镜像中重编译，并用扩展的实际算子验证；仅仅 `import` 成功还不能证明执行路径都可用。

### 11.11.4 单卡正常，多卡或多节点失败

单卡 CUDA 运算不经过完整的分布式通信路径。继续核对 NCCL 的初始化日志、GPU 与网卡设备是否暴露、容器网络和目标 RDMA 路径。网络章节讲具体通信机制，本章只帮助判断镜像和运行时是否把必要的软件与设备准备好。

### 11.11.5 本地能跑，集群失败

把本地和集群的 digest、驱动、GPU 型号、运行时、设备可见性、挂载路径、启动命令、关键环境变量、模型和数据版本逐项比对。先找出第一个不同项，再用一条最小测试验证它。tag 一样不证明 digest 一样，镜像一样也不证明主机运行条件一样。

## 11.12 面试回答：怎样设计 AI 训练平台的容器环境

面试回答可以从一次实际任务讲起：

> 我会用镜像固定应用用户态，比如框架、依赖和代码；GPU 仍依赖宿主机驱动与容器运行时暴露设备，所以会把镜像、驱动、GPU 和运行时配置分开记录。构建时按变化频率组织缓存层，用锁文件和镜像 digest 追溯构建输入与产物；构建秘密通过 secret mount 提供。上线前会从设备可见、框架单卡运算、原生扩展，到多卡通信和真实任务逐层验证。运行时记录镜像 digest、驱动、GPU、框架、代码、数据和启动参数。遇到开发机能跑、集群失败时，沿这条链逐项比对，而不是同时升级所有依赖。

接下来要能回答面试官的追问：

- **镜像里装了 CUDA，为什么还会缺驱动？** 镜像里的用户态库仍要通过宿主机驱动访问 GPU。
- **`nvidia-smi` 的 CUDA UMD Version 是什么？** 是驱动支持的最新 CUDA 版本，不等同于本机或容器安装了哪个 Toolkit。
- **tag 和 digest 有什么区别？** Tag 可被重新指向；digest 指向具体内容，追溯和回滚要保存实际 digest。
- **为什么 PyTorch 能导入还不能上线？** 导入没有验证真实 CUDA 算子、原生扩展、显存、分布式通信、数据挂载和任务入口。
- **有 SBOM、扫描和签名就安全吗？** 它们分别提供组成、风险和来源证据；平台还需要处置规则、验证策略、权限控制与运行时隔离。

## 11.13 本章小结

容器镜像固定应用用户态的一部分，不会把宿主机内核和 GPU 驱动一起打包。GPU 能否在容器里工作，要看宿主机驱动、容器运行时、设备与驱动组件暴露、CUDA 用户态和框架扩展是否组成受支持的组合。依赖版本号相同不是兼容证明，`nvidia-smi` 也不是 Toolkit 安装检查。遇到故障时，从镜像身份开始，逐层验证设备、框架、扩展和通信；记录 digest 以及镜像外的运行条件，才能复查和重建环境。

下一章继续看 Kubernetes：集群怎样发现 GPU、把设备分配给作业，并处理资源请求与调度。

## 本章面试题

**Q1：容器镜像、容器和仓库分别是什么？**
回答要点：镜像是由层/文件系统/元数据（含依赖、应用、配置）构成的不可变模板；容器是镜像实例加可写层、进程/命名空间/cgroups；仓库/registry 存储和分发镜像（tag/digest/签名）。运行环境一致性来自镜像+运行时/驱动/挂载，不只镜像 tar。

**Q2：镜像层、可写层和持久数据怎样分工？**
回答要点：镜像层只读可共享/缓存；容器可写层在生命周期结束/删除后丢失且不适合大/持久数据；训练数据/checkpoint/模型/日志应挂载外部卷/存储并控制权限/清理。把大量写入/模型放可写层会丢/爆/难复用。

**Q3：构建镜像时缓存、上下文和多阶段构建要注意什么？**
回答要点：Dockerfile 层顺序影响缓存命中（先依赖后代码）、构建上下文过大会慢/泄露；多阶段构建/清理缓存/固定基础镜像/digest/最小运行时减少体积和攻击面。构建可复现需固定依赖/源/环境/版本。

**Q4：为什么依赖锁定不等于环境版本相同？**
回答要点：Python/conda 锁住包但可能依赖驱动/CUDA/系统库/编译器/ABI/硬件/CPU 指令/镜像基础层/环境变量/挂载；版本号相同也可能源/构建/ABI 不同。需锁定完整镜像/驱动兼容矩阵/系统库并以运行时验证（nvidia-smi/框架/原生扩展）。

**Q5：GPU 容器怎样访问设备？**
回答要点：需要宿主驱动/设备节点（/dev/nvidia*）、NVIDIA container runtime/device plugin 等把设备/CUDA 库/驱动能力暴露给容器（--gpus/资源声明）；镜像一般带用户态 CUDA/cuDNN/框架但匹配宿主驱动。权限/设备/MIG/共享和隔离需配置。

**Q6：驱动与 CUDA 的版本属于哪一层，怎样匹配？**
回答要点：内核驱动（NVIDIA driver）/宿主带 API/兼容范围，容器内用户态 CUDA runtime/库/框架/cuDNN/编译器（nvcc）各自版本；driver 需满足 CUDA 最低要求且 ABI/兼容/硬件架构匹配。版本冲突会出现看不到 GPU、初始化失败或原生扩展错误。

**Q7：框架、原生扩展与逐层验证怎么做？**
回答要点：先确认设备可见/驱动（nvidia-smi/设备节点）→CUDA/GPU 初始化→框架能创建 tensor/跑小 kernel→原生扩展（CUDA/cuDNN/NCCL/flash-attn/自定义算子）加载/ABI→多卡/NCCL/网络。逐层排除而不是只看到 pip 安装成功。

**Q8：训练镜像和推理镜像为什么按任务不同？**
回答要点：训练需要 optimizer/checkpoint/数据加载/分布式/调试/编译工具，镜像大/多依赖/长生命周期；推理需最小运行时/低延迟 kernel/量化/服务协议/安全加固/更快启动、配合版本化模型/engine。共用大训练镜像给推理会拖慢/扩大攻击面。

**Q9：镜像供应链与运行安全的关键点有哪些？**
回答要点：固定基础镜像/digest/签名/来源/漏洞扫描/依赖/许可、最小权限/非 root/只读文件系统/capabilities/seccomp/网络/Secret 不烘焙镜像/构建环境隔离/可复现构建；运行时挂载/提权/设备/网络/宿主机 socket 风险。

**Q10：记录一次任务实际运行环境需要什么？**
回答要点：镜像 digest/名称/tag、驱动/CUDA/框架/库版本、主机/GPU/固件、启动命令/参数/环境变量（脱敏）、挂载/数据/代码 revision、资源/拓扑、容器运行时/配置、时间/任务 ID；用于复现/排障/审计，不能只记镜像 tag。
