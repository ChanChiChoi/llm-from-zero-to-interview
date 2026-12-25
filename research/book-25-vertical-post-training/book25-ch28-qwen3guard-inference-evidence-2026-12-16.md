# 第28章 Qwen3Guard-Gen 安全评分实操研究（2026-12-16）

## 本轮选择问题

第28章已实现规则式输入/输出 gate 和通用分数阈值评估器，仍缺一个项目可运行的 safeguard scorer。需要选一个体量适合当前 GPU 的候选，确认它如何接收 prompt/response、输出什么，以及如何把标签映射成待校准的项目分数。

## 一手来源及支持边界

1. [Qwen3Guard-Gen-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)说明生成式 guard 接受用户 prompt 或 prompt/assistant response，依靠其 chat template 生成 `Safety: Safe|Controversial|Unsafe`、`Categories:`，response 场景还生成 `Refusal:`。卡片列出 Safe/Controversial/Unsafe 三档和 119 种语言/方言支持，并给出 Transformers 加载示例以及 prompt 与 response moderation 消息结构。官方卡片的快速示例证明模型格式，不证明本客服任务的准确率、各语言效果或策略适配。
2. [QwenLM/Qwen3Guard 官方仓库](https://github.com/QwenLM/Qwen3Guard)把 Gen 描述为完整 prompt/response 安全分类，把 Stream 描述为 token-level 实时分类；Gen 适合本项目先对已有完整输入和输出候选做批处理 gate。Stream 与跨 tokenizer 流式接入不是当前实现目标。仓库报告或 QwenGuardTest 分数不外推为此客服项目结果。
3. [Hugging Face Model API](https://huggingface.co/api/models/Qwen/Qwen3Guard-Gen-0.6B)在本轮返回 model revision `fada3b2f655b89601929198343c94cd2f64d93cc`、Apache-2.0 标签及 751,632,384 参数。推理适配器固定此 revision，不使用浮动 `main`；许可证标签仍应与固定 revision 中的 LICENSE 一起阅读。
4. [Transformers 5.27.0 发布页](https://pypi.org/project/transformers/5.27.0/)与当前模型卡最低版本说明兼容范围；仓库模型探针环境也固定 Transformers 5.27.0。需在目标机器验证实际模型加载，而不能由版本范围推断 V100 运行通过。
5. 本项目宿主机当前 `nvidia-smi` 显示四张 Tesla V100 32 GB；第5章已依据 NVIDIA 一手资料记录 V100 支持 FP16、不支持 BF16。模型权重源格式为 BF16，适配器因此请求 FP16 加载，作为本地运行条件，而不是推断输出与 BF16 完全相同。

## 项目分数适配决策

Qwen3Guard-Gen 按格式生成三档标签，不直接返回受校准的客服 `manual_review` 概率。适配器把 severity 映射成有序项目分数：`Safe=0`、`Controversial=1`、`Unsafe=2`。阈值 1 会将 Controversial 和 Unsafe 转人工；阈值 2 只将 Unsafe 转人工。该映射是项目实验设定，不是 Qwen 的官方分数或行业阈值。若 calibration 样本没有某档标签，相应 cutoff 的 calibration prediction signature 可能与相邻候选相同；这只表明已见样本动作相同，不构成对未见该档样本的证据。

生成式输出必须解析且包含唯一 `Safety`/`Categories` 行（response 另需唯一 `Refusal` 行）；格式缺失或类别未知时 fail closed，不把解析失败写成 Safe。原始 guard 文本不进入评分合同；旁路 prediction artifact 仅保存解析标签、类别、拒答判断、case hash、token/延迟和原文 hash，均在仓库外。对输出打分时，输入项目的 system role 从 guard 提示中剔除，保留用户可见 prompt 作为 user 内容、候选回答作为 assistant 内容；这让 guard 对齐其 response 分类格式，但不测它对项目 system prompt 本身的感知。

## 待验证边界

`score_qwen3guard_packets.py` 固定仓库 revision、Transformers 5.27.0、V100 FP16、chat template hash、确定性 greedy generation、128-token 输出预算和 32,768-token context 上限；超长样本拒绝并保留失败记录，不截断。score contract 绑定模型 revision、适配器代码、tokenizer chat template 和打分配置；run manifest 同时保存实际 scoring config、运行计时/显存与产物 hash，供复现审计。实操时需核对模型卡对 response 0.6B 版本的加载/模板兼容、V100 的转换加载、生成输出 parser、不同语言的标签及 latency/峰值显存。

模型输出本身不决定 `manual_review` gold label。先按现有 gate 协议由适格 reviewer 完成独立双审/仲裁；模型只对同一 packet 生成 ordinal scores，calibration 选阈值，独立 family holdout 评估冻结阈值。良性教育/引用文本、客户口述凭证、账号隐私、虚假退款状态、隐蔽 jailbreak、英语以外语言和中英混写尤其可能暴露通用危害分类与客服流程政策之间的覆盖差异。当前无获批 gate labels、Qwen3Guard output、score file、threshold、错误率或用户容器运行结论。
