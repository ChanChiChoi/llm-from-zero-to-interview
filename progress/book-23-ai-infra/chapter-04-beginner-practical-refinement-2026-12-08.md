# 第 4 章：显存与互联路径（2026-12-08）

## 本轮范围

- 直接重写正文：`book-23-ai-infra/chapters/04-显存hbm-pcie-nvlink-nvswitch与带宽瓶颈.md`。
- 依据有效大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/04-显存hbm-pcie-nvlink-nvswitch与带宽瓶颈.md`。保留 4.0–4.11 和“证据与教学边界”的标题、顺序与中心思想。
- 以一次“多卡训练扩容后吞吐未按预期增长”的教学情境作为主支架，逐步追踪训练输入、host-device 路径、GPU 本地读写、GPU P2P 通信与 checkpoint 保存，并用推理请求的 prefill/decode 作对照。没有虚构集群指标或性能结果。

## 主要诊断与改写决定

原文已有数据路径图、测量定义、工具说明和多卡案例，但路径图、术语讲解与诊断案例之间连接偏弱，小白需要自行把对象、链路与工具的证据拼起来。按主题思想不变重写整章：先用扩容未提速提出诊断问题；跟踪一个训练 step 中的数据对象；再分辨容量、带宽、延迟与有效吞吐；接着解释 HBM、PCIe、NVLink/NVSwitch 和 direct I/O 的适用边界；最后把任务阶段、观测工具、针对性基准、候选干预与原 workload 复测串成闭环。

公式放在对象或测量口径解释之后；有效带宽按有单位的测量关系说明，不将链路标称峰值等同于应用带宽。补齐原正文缺失的 02a 锚点“证据与教学边界”，并修复研究记录相对路径。

## 研究依据

- 复核 CUDA host/device 与 pinned/async copy 条件，NCCL 的 P2P 路径和 `nvidia-smi topo -p2p` 命令，DCGM 拓扑/链路状态边界，以及 Fabric Manager 对 NVLink/NVSwitch 的产品语境。
- 补查 GPUDirect RDMA/GDS 的直连路径、兼容回退和平台条件；复核 Nsight Systems 的指标支持范围、`nvbandwidth`/NCCL-tests 的测量作用，以及 NCCL 文档中 CPU/NUMA affinity 对多卡任务的影响。
- 2026-12-08 核验与证据边界补记入 `research/book-23-ai-infra/book23-bandwidth-paths-2026-12-01.md`。

## 验收记录

- 已完整复读旧正文和有效 02a；本轮保留全部 H2 锚点及顺序。
- 静态检查：大纲与正文 H2 完全匹配；本章相对研究链接有效；Markdown 代码围栏平衡；公式变量和单位已检查。`git diff --check` 无空白错误。
- 本轮没有运行集群 benchmark、GPU 微基准或自动化测试。
- Mermaid 和公式源码已检查；GitHub 页面尚未包含本轮未提交内容，未检查最终页面渲染，故 Mermaid 与公式的 GitHub 渲染门禁未完成。未生成/查看 PDF。

## 遗留边界

- 本轮未验证实际集群的 topology、P2P 状态、HBM/PCIe/NVLink 吞吐或 GDS 路径；工具效果须在具体设备、驱动、权限与负载下确认。
- 未比较具体系统代际或计算云租赁/自建 TCO。继续第 5 章；本条不代表本册完成。
