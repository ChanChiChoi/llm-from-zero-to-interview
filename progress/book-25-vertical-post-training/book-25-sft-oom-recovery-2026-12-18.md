# 第25册：SFT 训练 OOM 失败证据路径（2026-12-18）

## 用户确认的结构原则

本轮再次确认：总纲可以随项目优化；每章内部目录、章纲和是否新增章节都要等实际数据、运行、评估或改进过程出现新的攻关点后再判断。当前章节数、标题、顺序和目录均为工作版本，不能阻止后续拆分、合并、移动、增删或同步修订正文。本轮只补齐 SFT/PEFT 失败证据路径，没有根据假设新增章节；未来实际 OOM、评估或安全审查若暴露独立的教学问题，再连同总纲、目录、章纲、正文和实操台账一起改。

## 本轮实现

- 新增不在普通导入/预检时加载 PyTorch 的共享模块 `projects-25-vertical-post-training/customer-support-workflow/scripts/cuda_oom_reporting.py`，提供 CUDA OOM 上下文、阶段标记、显存诊断与 side report 写入器；捕获 `torch.cuda.OutOfMemoryError` 后尝试生成 `cuda-oom-failure-<UTC时间>-<PID>.json`，然后重新抛出原异常，保留 traceback 和非零退出。
- raw-action 全参数 SFT、PEFT、response-SFT 和 DPO runner 共用该写入器。阶段覆盖 tokenizer/数据编码、底座模型加载、adapter/reference 准备、Trainer 初始化、训练/偏好验证、checkpoint 写入、loss/生成评估、artifact hash 与最终报告写入。DPO 的一般 `failure-report.json` 仍覆盖 `trainer.train()`/`trainer.evaluate()` 异常，并增加训练或偏好验证 phase；OOM side report 扩展到其余可识别阶段。
- 报告只收集参数、数据/model 摘要/hash、阶段、Python/PyTorch/CUDA runtime、CUDA 可见卡和 allocator 环境设置、allocator backend、GPU global free/total 快照、PyTorch allocator 当前计数/高水位、峰值计数器重置阶段，以及实际入口脚本与共享 OOM helper 的 SHA-256；不收集训练样本正文。OOM 后的 CUDA 查询属于尽力诊断，单项失败会记录错误；报告写入失败不会覆盖原始 OOM。
- 更新第九章、第十章、第十五章和项目 README：说明该文件何时写出、失败退出行为、报告边界及仍需保留的命令、stdout/stderr、preflight 和容器内 `nvidia-smi`。补充 PyTorch 2.10 官方 OOM 异常文档与 allocator 文档的研究范围/证据边界。

## 验证与未完成项

- 四个 runner 均通过 Python AST 静态语法解析；目标文件尾随空白检查和 `git diff --check` 通过。
- 官方来源：PyTorch 2.10 `torch.cuda.OutOfMemoryError` API 与 CUDA memory management 文档；外部事实和适用边界已写入 [`SFT 研究证据`](../../research/book-25-vertical-post-training/book25-ch09-sft-practice-evidence-2026-12-08.md)。
- 当前宿主 Python 无法导入 PyTorch；`nvidia-smi` 显示 V100 0–2 空闲，GPU 3 有其他 Python 进程占用约 12.6 GiB。已有 `zzc`、`zzc1` 等通用容器，但没有识别到第25册专用训练容器。本轮未进入这些容器、未启动训练、未下载模型或运行评估。
- OOM 捕获、JSON 落盘、异常后各 CUDA 查询能否成功，以及阶段字段是否与目标容器真实 trace 完全吻合，均待用户目标环境实跑；仅捕获 `torch.cuda.OutOfMemoryError`，其他 CUDA/驱动异常仍由原路径报告。共享 helper 对非 OOM 异常先做类型快筛，不导入 PyTorch。

## 后续接续

待用户启动/迁移目标容器并回传日志后，先对照 preflight、side report、完整 traceback 和失败前后 `nvidia-smi` 核实失败阶段，再每次只改一个资源变量复跑。真实运行暴露的新问题如果需要独立解释，就及时修订章内目录/章纲或新增章节；目录不会因当前草稿而冻结。
