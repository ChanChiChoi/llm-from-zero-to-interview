# 第十四册 PyTorch 与深度学习工程：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第十四册本轮精修核对 2026 年 PyTorch 发行、编译/动态形状与 AMP/分布式工程资料。下列内容绑定官方博客/文档版本与硬件条件；不构成目标版本/设备/负载的性能或兼容性保证，本轮未运行新代码或独立复现基准。

## 1. PyTorch 2.15 Release Blog（官方博客，2026-12-24 检索）

- 来源：https://pytorch.org/blog/pytorch-2-15-release-blog/ 。检索到的发布说明称 PyTorch 2.15 包含：
  - 重写的 NCCL backend 成为默认，带可在挂起时转储信息的 flight recorder；提供 TORCH_DIST_USE_NCCL2=0 或 nccl-legacy 回滚路径；通信器随 process group 创建，支持新版本 NCCL 的 shrink/grow 重配置。
  - torch.distributed 增加一侧（one-sided）传输 Python API，NIXL 为首个 backend；页面标注 API Unstable，可通过 store 连接 peer、无需 process group/collective，read_stream/write_stream 可挂在 CUDA stream 上并由 torch.cuda.graph 捕获。
  - FSDP2 与流水线并行提供更细的精度/通信控制：精度敏感参数（如 MoE router gate/norm）可用 MixedPrecisionPolicy 覆盖保持 fp32、其余 bf16；完整梯度累积步可捕获进单个 CUDA graph；梯度可按参数设置 grad_dtype 并在 .grad 中累积、归约与计算重叠等。
  - 还列出 Blackwell NVFP4 LLM decode 的 NVGEMM、Apple Silicon FP8/加速 decode、ROCm/Intel/CUDA 13.2 等平台更新。
- 正文写入第 7 章 7.22 与资料条目，明确是 2.15 版本博客/特定硬件与软件组合的功能说明；默认行为、API 稳定性、性能和兼容性会随版本/GPU/网络变化，不能把 NCCL2 默认/新 API 当集群性能或容错保证。

## 2. torch.compile 编程模型与动态形状（官方文档/官方 devlog）

- PyTorch 2.14/2.12 文档“torch.compile 编程模型”（检索镜像 docs.pytorch.net.cn / docs.pytorch.ac.cn）系统列出 Dynamo 追踪、图断点（graph break）、guard、重编译、动态形状、fullgraph=True、error_on_graph_break 等概念与调试入口；正文第 8 章原本已引用 2.15 troubleshooting/fullgraph 文档，本轮将编程模型的概念结构整理写入 8.22，强调用日志/消融定位断点原因而非追求断点为零。
- 2026-06-24 PyTorch devlog《ShapesSpec: 一种统一、具描述性的动态形状 API》（检索镜像 docs.pytorch.com.tw/devlogs/dynamic_shapes/2026-06-24-shapes-spec）：提出跨 torch.compile、torch.export、make_fx 等入口的动态形状规格（ShapeVar/TensorSpec/ParamsSpec、unbacked 支持等），用于避免静默特化/统一编译产物动态规格。该 API/文档仍处演进/可能尚未在所有版本可用；正文只作版本化动态形状/编译排查背景，不假定目标环境支持或收益。
- 正文写入第 8 章 8.22 与资料条目；工程仍应先验证 eager/compiled 输出/梯度一致，再在代表性 shape/dtype/stride 和预热后的稳态窗口比较性能，记录编译冷启动/重编译/图断点/版本/硬件。

## 3. AMP/GradScaler 与梯度累积（官方文档）

- PyTorch AMP examples（2.14/2.15 文档）说明：GradScaler 缩放 loss 反向，累积分母/有效 batch 粒度上保持同一 scale；在有效 batch 完成后再 unscale、clip、step、update；多个 optimizer 分别 unscale/step，最终 scaler.update 一次；裁剪必须在 unscale 后。该内容支持第 2/6 章已有说明，本轮未新增数字或改动其原有边界。
- 既有章节以 PyTorch 2.15 文档核验的 API 语义、tensor/autograd/Module/DataLoader/DDP/FSDP/profiler/AMP 代码与静态 demo 状态保留；新增内容不声称在本地 GPU/多机运行。

## 4. 使用边界

- PyTorch 2.15、CUDA/ROCm/Apple/Intel 后端、分布式拓扑和硬件特性更新频繁；博客/文档条目是版本化工程证据，不是对所有安装或负载的保证。生产使用需核对实际安装版本/设备/驱动、运行/压测/质量/稳定性/回归。
- 本章教学 tensor/显存/损失/梯度/分布式分母/Transformer 实现例子是构造示例；静态审阅或既有已验证状态（按各章标注）不能替代目标环境运行。新资料通过检索摘要/页面内容核对，未独立运行 release 特性或 ShapesSpec。
