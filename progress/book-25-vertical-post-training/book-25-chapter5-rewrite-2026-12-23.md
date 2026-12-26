# 第25册第五章正文重写（2026-12-23）

## 2026-12-26 · 本机 V100 复验

补做 `--prompt-format chat` 与 `plain`，报告在工程 reports/base15-{chat,plain}.json。两次都成功；模板再次生成 64 token 并复读，纯文本生成 17 token，仅复述事实。更新 5.3–5.5 及章纲；不把内部坐席探针当成消费者评估。

第 25 册独立环境已用 `uv sync --extra gpu` 安装。找到 `/home/zzc/book25-runtime/hf-cache`，旧 fixed-snap 的绝对链接已失效。将固定快照元数据和单独校验的权重链接到 `/tmp/tmp.UnSVtOaXWG/hf/hub` 下的标准快照目录，不改原缓存。1.5B 文件 SHA-256 为 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796`。设 HF_HOME 为上述 hf 目录、HF_HUB_OFFLINE=1、CUDA_VISIBLE_DEVICES=1，运行工程 README 的离线探针。FP16 生成峰值 2.892 GiB，输出重复问题和角色残片，非可用回复。仅确认基座能加载和生成，尚未定位模板、解码或模型因素，也不是消费者评测。

## 任务与模式

- 用户要求进入第五章修改；采用模块 02 主题思想不变重写，保留有效 02a 章标题与 5.1–5.5 标题，读取旧正文与 research/book-25-vertical-post-training/book25-ch05-model-runtime-evidence-2026-12-08.md，本轮联网复核 PyTorch cu128/Volta 兼容线索。

## 主要改写

- 开头从“轻量基线后为什么先选模型与探针”入手，强调不要把模型规格或安装命令当作训练证据。
- 5.1 解释 Base/Instruct/领域 checkpoint/教师模型角色，保留四个 Qwen2.5 候选的用途、固定 revision、许可标签和主链/支线分工；给英文模型和指标补中文释义。
- 5.2 按方法拆资源：全参数 SFT、LoRA、QLoRA、RM/偏好、PPO/GRPO rollout/KV cache、蒸馏教师分布；解释显存不能只按参数量估算，并说明 4×32GB 不等于可用总量。
- 5.3 保留 V100 compute capability 7.0、FP16 vs BF16、PyTorch 2.10+cu128 与 2.11 移除 Volta 的兼容边界、Transformers 5.27.0、固定 Hub SHA、safetensors/关闭 trust_remote_code、chat template 与 add_generation_prompt；强调独立依赖环境。
- 5.4 保留独立 venv、安装/探针运行命令与四个模型命令，补充实际 V100 环境的预检事实（项目记录中 4×Tesla V100、Python 3.12.9、torch 2.10.0+cu128、Transformers 5.27.0），但说明各候选以各自报告为准。
- 5.5 用证据层级表区分环境信息、可加载、可生成、最小训练、方法任务闭环；保留失败排查顺序与探针仅作短文本功能验证的边界，结尾衔接第六章训练数据格式。

## 验证与遗留

- 标题与 02a 一致；本地链接检查无断链；5 个代码围栏成对；git diff --check 通过；无数学公式。
- 未改其他章节；内容覆盖章纲 5.1–5.5，保留编译/虚拟环境命令均为项目入口命令。
