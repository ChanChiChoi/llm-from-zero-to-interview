# 第 23 册第 11 章研究记录：容器、GPU 运行时与环境复现

- 研究日期：2026-12-02
- 主题：Docker 镜像与容器生命周期、NVIDIA GPU 容器运行时、CUDA 驱动兼容、依赖与供应链证据。
- 证据状态：官方资料支持机制说明；具体组合仍须按平台、GPU、工具链及版本验证。

## 核心发现

1. Docker 容器是共享主机内核的隔离进程；镜像层作为只读基础，启动容器时再叠加可写层。容器删除时，可写层中的临时变化不应被当作持久数据。卷或绑定挂载负责把生命周期独立的数据交给容器。
2. GPU 容器依赖宿主机安装的 NVIDIA GPU 驱动以及容器工具链对设备和驱动组件的暴露。NVIDIA Container Toolkit 文档覆盖 Docker、containerd 等运行路径，并提供 CDI 支持；具体暴露方式与引擎配置相关。驱动能力筛选会影响哪些驱动库或二进制进入容器，其中 compute 用于 CUDA 计算，utility 支持 NVML/nvidia-smi 等管理能力。
3. CUDA 兼容有向后兼容、小版本兼容和 forward compatibility 等不同路径。CUDA 11 之后的小版本兼容有功能限制；依赖新驱动功能或使用较新 PTX 的应用可能不能在旧驱动上运行。Forward compatibility 需要满足受支持平台、GPU 与软件包条件。应从对应 Toolkit Release Notes 和 Compatibility Guide 查具体最低驱动及例外，不能用单一版本比较式替代兼容性判断。
4. nvidia-smi 的 CUDA Version（现文档称 CUDA UMD Version）是驱动支持的最新 CUDA 版本，通常但不总是等于机器安装的 Toolkit 版本。实际 Toolkit 应由对应安装位置、包管理器或开发工具查询；框架包的 CUDA 用户态依赖也要独立识别。
5. Docker 构建缓存依赖 Dockerfile 输入与层顺序；.dockerignore 用于排除无关构建上下文，多阶段构建可把编译环境和最终产物分开。镜像 tag 可变，digest 可精确指向内容；pin digest 需配合计划内的安全更新。
6. Docker BuildKit 提供临时 secret mounts；ARG 和 ENV 可能暴露在镜像元数据、构建历史或最终环境，因此不适合传递构建凭证。镜像 SBOM 描述软件组成，provenance 描述构建过程；二者可为审查和策略校验提供材料，但不能代替信任决策、漏洞处置或运行时隔离。
7. PyTorch 的 CUDA 可用性接口仅返回当前 CUDA 是否可用；它不能代替真实算子、扩展 ABI 或分布式通信验证。PyTorch 自定义扩展的构建涉及系统 C++ 编译器、CUDA 工具链、共享库和 ABI；具体兼容性还要对照扩展与框架版本。

## 证据边界与写作限制

- 不提供跨 CUDA、GPU、发行版和驱动分支通用的最低版本表；在正文引导读者查看对应版本的 NVIDIA release notes 和 compatibility matrix。
- 不把 nvidia-smi 的 CUDA 字段解释成安装 Toolkit 版本。
- 不把容器描述成独立内核或强安全边界；多租户安全取决于宿主机、运行时、能力、挂载、凭证和访问策略。
- 不把同一个镜像 digest 等同于相同执行条件或 bitwise reproducibility。
- 不用未经本地测量的镜像大小、缓存命中率、启动时间或固定合格阈值；这些数据由 registry、节点缓存、存储与启动链路共同决定。
- SBOM、扫描、provenance、签名是不同证据/控制；生成其中任一项都不意味着镜像无漏洞或可以无条件信任。
- PyTorch 的 API 示例以当前官方文档为准；主分支文档会持续更新，扩展构建与框架 ABI 应以项目实际依赖版本对应的文档和本地构建结果为准。

## 主要来源

1. NVIDIA, CUDA Compatibility Overview: <https://docs.nvidia.com/deploy/cuda-compatibility/latest/>
2. NVIDIA, Minor Version Compatibility: <https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html>
3. NVIDIA, Forward Compatibility: <https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html>
4. NVIDIA, CUDA Toolkit Release Notes: <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>
5. NVIDIA, nvidia-smi documentation: <https://docs.nvidia.com/deploy/nvidia-smi/index.html>
6. NVIDIA Container Toolkit, Installation Guide: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>
7. NVIDIA Container Toolkit, Specialized Docker Configurations: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html>
8. NVIDIA Container Toolkit, CDI Support: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html>
9. Docker Docs, Build best practices: <https://docs.docker.com/build/building/best-practices/>
10. Docker Docs, Image layers and build cache: <https://docs.docker.com/learn/content/how-image-layers-and-the-build-cache-work/>
11. Docker Docs, Containers and VMs: <https://docs.docker.com/learn/content/what-is-a-container/>
12. Docker Docs, Build secrets: <https://docs.docker.com/build/building/secrets/>
13. Docker Docs, Build attestations: <https://docs.docker.com/build/metadata/attestations/>
14. Docker Docs, SBOM attestations: <https://docs.docker.com/build/metadata/attestations/sbom/>
15. PyTorch Docs, torch.cuda.is_available: <https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html>
16. PyTorch Docs, C++/CUDA Extensions: <https://docs.pytorch.org/docs/stable/cpp_extension.html>

## 2026-12-08 官方资料复核补充

本节是本次正文精修前重新核对的官方资料。记录当前文档的事实和边界；它不把示例的版本号当成项目推荐矩阵。

### CUDA、驱动和 GPU 容器运行时

- NVIDIA CUDA Compatibility Guide：<https://docs.nvidia.com/deploy/cuda-compatibility/latest/>；Minor Version Compatibility：<https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html>；Forward Compatibility：<https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html>；CUDA Toolkit Release Notes：<https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>。检索日期：2026-12-08。当前指南列出 CUDA 11 及之后同一大版本系列的小版本兼容机制，同时标明最低驱动、功能限制、PTX 与目标架构等条件；Forward Compatibility 需使用特定 compatibility package，适用平台和 GPU 受限。正文不复制固定驱动数字表，要求按实际 Toolkit Release Notes 和 GPU/平台核对。
- NVIDIA `nvidia-smi` 文档：<https://docs.nvidia.com/deploy/nvidia-smi/index.html>。当前文档将旧字段 `CUDA Version` 标为弃用，以 `CUDA UMD Version` 表示驱动支持的最新 CUDA 版本；通常但不总是等于主机安装的 Toolkit 版本。该字段不代表容器框架实际加载的库。
- NVIDIA Container Toolkit Install Guide：<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html>；Specialized Docker Configurations：<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html>；CDI Support：<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html>。当前文档要求先有宿主机 NVIDIA 驱动，说明运行时配置、CDI 设备注入和 driver capabilities；其中 `compute` 对应 CUDA/OpenCL，`utility` 对应 NVML 和 `nvidia-smi`。具体配置随容器引擎、Toolkit 和集群设备管理方式变化。
- PyTorch 安装选择器：<https://docs.pytorch.org/get-started/>；PyTorch 2.15 `torch.cuda` 文档：<https://docs.pytorch.org/docs/2.15/cuda.html>。检索时安装页显示 PyTorch Stable 2.15 并提供多个 compute platform 选项。安装组合随当前稳定版变化；章节不把某条安装命令推广为固定方案，部署时应依据实际 PyTorch build 选择并在目标镜像验证。
- PyTorch C++/CUDA Extensions：<https://docs.pytorch.org/docs/stable/cpp_extension.html>。文档说明加载 CUDA 扩展需要对应 Toolkit/`nvcc` 及编译依赖，并涉及 compiler ABI 与 `TORCH_CUDA_ARCH_LIST` 等目标架构设置。不能从 Python 包版本号相同推断二进制扩展可加载。

### Docker 镜像、构建与密钥

- Docker 镜像层和构建缓存：<https://docs.docker.com/learn/content/how-image-layers-and-the-build-cache-work/>。当前文档说明镜像层只读，运行容器增加可写层；删除容器会删除其可写层内容。持久数据使用 volume 或 bind mount 等独立生命周期存储。
- Docker Build Best Practices：<https://docs.docker.com/build/building/best-practices/>。文档说明 `.dockerignore` 排除构建上下文内容、Dockerfile 指令顺序影响缓存复用，并建议 digest pin 与更新管理结合使用。
- Docker Build Secrets：<https://docs.docker.com/build/building/secrets/>；Build Variables：<https://docs.docker.com/build/building/variables/>。官方文档明确不应以 `ARG` 或 `ENV` 传入构建凭据；BuildKit secret/SSH mounts 在具体构建指令期间提供秘密，不把它们持久化到最终镜像。构建命令仍可能打印或复制凭据，需另行审查日志和脚本。
- Docker Build Attestations：<https://docs.docker.com/build/metadata/attestations/>。SBOM 与 provenance 是不同的构建证据，生成它们本身不等于漏洞已处置或部署策略已验证。

本次只核对官方文档，没有在不同宿主机、GPU、镜像和运行时组合上构建/启动容器，也没有运行 CUDA 扩展、多卡通信或集群故障演练。兼容性判断和镜像性能仍须在目标硬件、驱动、框架与运行时版本上实测。
