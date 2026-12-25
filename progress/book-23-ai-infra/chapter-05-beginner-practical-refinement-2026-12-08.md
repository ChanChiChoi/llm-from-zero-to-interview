# 第 23 册第 5 章精修记录：GPU 利用率与训练效率指标

- 日期：2026-12-08
- 目标：围绕“GPU 利用率高、有效 token/day 偏低”的假设训练运行记录，帮助小白先分清训练是否正确推进、运行速度、设备活动和模型计算效率，再根据证据排查；公式放在对应机制解释之后。
- 方式：主题思想不变重写，直接替换原章节。

## 诊断与改写

原稿已有 MFU/HFU、GPU 指标和扩展效率的覆盖，但读者容易先看到指标名与公式，再自行猜测各指标怎样与端到端训练进展相连。章节因此改以同一份假设运行记录为主支架，先区分训练质量、有效 token、墙钟吞吐和设备活动，再讲 GPU utilization、goodput、MFU/HFU、多卡扩展和 profiler 证据。公式均在使用场景与量纲解释后出现；工具指标作为具体实现，不外推为统一标准。

## 本轮修改

- 保留 02a 第 5 章全部 H2 锚点，并补齐“证据与教学边界”。
- 统一 token、step time 与 goodput 的统计边界；说明异步数据、通信和 checkpoint 的 span 可能重叠。
- 将 NVML GPU/memory utilization、DCGM activity、显存容量、MFU 与 HFU 分开解释；MFU 的 $6N$ 近似标明结构假设，HFU 不用作独立排名。
- 区分 strong/weak scaling 与通信关键路径暴露；补充面板字段、证据表、面试题与可复查练习。
- 研究新核验见 `research/book-23-ai-infra/book23-training-efficiency-2026-12-01.md` 的 2026-12-08 补充段。

## 验收状态

- 02a H2 对照：13 个 H2 与章节一致。
- Markdown 静态检查：围栏成对，研究链接可解析，无行尾空格。
- 公式口径：手工核对 token/s、MFU/HFU 的分子分母量纲及 $6N$ 适用边界；未做本地训练测量。
- `git diff --check`：待本轮相关文件修改后复核。
- GitHub 公式与 Mermaid 渲染：未发布前未实际检查；未构建 PDF、未运行 benchmark 或测试。

## 遗留边界

需要在目标仓库的渲染平台检查公式显示。本章阈值与训练时间线均未假装来自生产数据，具体问题定位仍需目标集群的 profiler、DCGM/NVML 和 run 配置。
