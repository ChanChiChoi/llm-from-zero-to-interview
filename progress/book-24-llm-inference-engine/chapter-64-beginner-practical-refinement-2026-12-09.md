# 第 64 章精修记录

## 本次处理

- 直接替换 `book-24-llm-inference-engine/chapters/64-dspark附加推测解码模块.md` 正文，保留大纲 64.0–64.12 全部章节锚点。
- 面向初学者按接入顺序讲 base target、DSpark 附加模块和 engine 的分工，再走 artifact 配对、候选验证、状态提交/回滚、启动检查、成本评估和灰度回退。
- 将原先较早出现的成本公式改为 100-token 请求的账单式拆解；用状态表和两种 runtime 的配置证据组合说明，不从抽象公式起讲。
- 结合 DSpark 论文、DeepSpec 仓库、模型卡、DeepInfer 部署问答和 TensorRT-LLM 示例，明确每类来源可证明的范围及配置版本边界。研究依据见 `research/book-24-llm-inference-engine/book24-dspark-serving-evidence-2026-12-09.md`。

## 静态核对

- 正文与大纲标题锚点逐项核对。
- 检查公式定界符、命令围栏、相对链接和空白格式。
- 未运行测试、PDF 构建、推理服务或 benchmark。

## 后续

- 继续按顺序精修第 65 章及后续章节，保持小白读者、工程实战和资深工程师面试目标。
