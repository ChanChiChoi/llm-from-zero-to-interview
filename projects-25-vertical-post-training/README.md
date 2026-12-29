# 第25册配套代码与外部资产目录

本目录存放第25册《从通用模型到垂域模型——客服流程后训练全流程实战》的配套工程项目和固定来源的外部资产。

## 独立环境

安装 uv 后，从仓库根目录执行：

```bash
cd projects-25-vertical-post-training
uv sync
uv run python customer-support-workflow/scripts/baseline_next_step.py --help
```

默认环境包含数据处理和传统基线依赖，不包含模型权重、数据集或 GPU 训练栈。下级 README 的 `--project` 命令从仓库根目录运行。

在 Linux x86_64、驱动兼容 CUDA 12.6 的 NVIDIA 机器上，可在本目录启用模型实验依赖。首次加载需要下载固定版本的权重；已有完整 Hub 缓存时，在命令末尾加 `--local-files-only`。

```bash
uv sync --locked --extra gpu
uv run --locked --extra gpu python customer-support-workflow/scripts/probe_model_runtime.py \
  --model Qwen/Qwen2.5-1.5B --output /tmp/book25-base15-probe.json
```

该组锁定 PyTorch、Transformers、Accelerate 和 PEFT。其他方法的专用依赖仍见对应 `requirements-*.txt`。后续 GPU 命令保留 `--extra gpu`；仅执行 `uv sync` 会恢复默认依赖。对照[单卡生成记录](customer-support-workflow/reports/base15-runtime-probe.json)时，既要看 `status`，也要读 `generation.response`：前者只说明程序跑完。

## 目录结构

第九章的 GaLore 分支需在本册目录运行 `uv sync --locked --extra gpu --extra galore`，再以 `uv run --locked --extra gpu --extra galore python` 启动该分支。仅装 `gpu` 不包含 GaLore。可选包能够导入不代表显卡支持所有量化算子。

- customer-support-workflow/：第25册当前主线的客服流程后训练项目（数据审计、合同、脚本、报告等）。
- external/abcd/：从 ASAPP 官方 ABCD 仓库固定版本拷贝的只读参考资产及其来源说明。

## 外部资产来源

external/abcd/ 中每个文件的原始仓库、固定 commit、原始 URL、SHA-256 和本地放置位置记录在 [external/abcd/SOURCE.md](external/abcd/SOURCE.md)。该目录只保存当前正文引用所需的官方脚本、说明文件和辅助 JSON；完整压缩数据文件位于仓库根目录的 data/abcd_v1.1.json.gz。

外部资产的许可与使用边界见 SOURCE.md；本地放一份来源记录是为了便于读者核对和离线复现，不改变原始项目的许可范围。
