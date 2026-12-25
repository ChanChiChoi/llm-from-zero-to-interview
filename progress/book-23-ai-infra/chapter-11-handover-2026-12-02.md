# 第 23 册第 11 章交接

- 日期：2026-12-02
- 状态：第 11 章正文修订和对应章节大纲已完成。
- 本轮遵从用户要求，未读取既有 progress 文件，也未打开或构建 PDF。

## 文件

- 正文：book-23-ai-infra/chapters/11-容器化基础-docker-镜像-驱动-cuda和依赖环境.md
- 章节大纲：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/11-容器化基础-docker-镜像-驱动-cuda和依赖环境.md
- 研究证据：research/book-23-ai-infra/book23-container-environments-2026-12-02.md

## 修改摘要

- 重写容器、镜像、仓库、运行时和宿主机内核之间的关系，明确容器化固定的是用户态环境的一部分。
- 补充镜像只读层、容器可写层、挂载数据的生命周期与 tag/digest 区别。
- 以 Docker 官方指南说明构建缓存、构建上下文、多阶段构建和 BuildKit 秘密挂载。
- 按 NVIDIA 官方资料解释宿主机驱动、CUDA 用户态、Container Toolkit、CDI 和 driver capabilities 的边界。
- 纠正 nvidia-smi 的 CUDA 字段误读，并说明小版本与 forward compatibility 的限制和查证路径。
- 解释框架扩展的 ABI 与构建依赖、逐层验证、镜像供应链证据、环境复现记录及常见故障排查。
- 删除原稿无依据的兼容性判定公式、镜像缓存/冷启动数字、固定验收阈值和16个合成坏样本审计 demo。

## 依据与验收

- 事实依据见研究记录，主要采用 NVIDIA CUDA Compatibility、NVIDIA Container Toolkit、Docker Build、PyTorch 扩展与 CUDA API 官方文档。
- 静态 Markdown 核对通过：代码围栏成对、内部研究链接有效、无行尾空格。
- git diff --check 通过。
- 本章不含数学公式，因此公式渲染验收不适用。代码片段作为读者示例检查源码，未在本地执行。
- 未读取或处理任何 PDF。

## 遗留边界与后续

- 具体 CUDA、驱动、GPU、框架和扩展组合仍需按目标部署平台及对应版本的官方支持矩阵验证；正文不声称存在跨平台通用版本组合。
- 下一步按顺序修订第 12 章；完成第 23 册全部 63 章、配套指南、简介、目录及全册核对后，才开始第 24 册。
